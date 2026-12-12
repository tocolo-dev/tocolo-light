#!/usr/bin/env bash
# Opt-in benchmark. All generated code, locks and binaries stay under target/.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
out="$root/target/uniffi"
export CARGO_TARGET_DIR="$out/cargo"
export RAYON_NUM_THREADS=1
mkdir -p "$out/probe"
cd "$out/probe"

# Seed the nested project from Lexcount's lock. Preserve the resolved lock on reruns.
if [[ ! -f Cargo.lock ]]; then cp "$root/Cargo.lock" .; fi
cp "$src/probe.rs" .
cat > Cargo.toml <<'TOML'
[package]
name = "lexprobe"
version = "0.0.0"
edition = "2024"
publish = false

[workspace]

[dependencies]
lexcount = { path = "../../..", features = ["ffi", "parallel"] }
uniffi = "=0.33.0"
thiserror = "2"
simdutf8 = "0.1.5"

[lib]
crate-type = ["cdylib"]
path = "probe.rs"

[features]
generate = ["uniffi/cli"]

[[bin]]
name = "bindgen"
path = "bindgen.rs"
required-features = ["generate"]

[profile.release]
lto = "thin"
strip = "symbols"

[profile.dev]
debug = 0
TOML
echo 'fn main() { uniffi::uniffi_bindgen_main(); }' > bindgen.rs
cargo build --release --lib
cargo build --locked --features generate --bin bindgen

case "$(uname)" in
    Darwin) ext=dylib ;;
    Linux) ext=so ;;
    *) echo 'Use macOS or Linux with Swift installed' >&2; exit 1 ;;
esac
lib="liblexprobe.$ext"
"$CARGO_TARGET_DIR/debug/bindgen" generate --language python --language swift \
    --no-format --out-dir "$out" "$CARGO_TARGET_DIR/release/$lib"

cd "$out"
# Both modules call the same Rust image with the same features, models and optimizations.
ln -sfn "cargo/release/$lib" "$lib"
ln -sfn "$lib" "liblexcount.$ext"
ln -sfn lexprobeFFI.modulemap module.modulemap
shim="$root/bindings/swift/Sources/CLexcount"
swiftc -O -emit-module -emit-library -module-name Generated -I . lexprobe.swift \
    -L . -llexprobe -o "libGenerated.$ext"
swiftc -O -emit-module -emit-library -module-name Lexcount -I "$shim" \
    "$root/bindings/swift/Sources/Lexcount/Lexcount.swift" -L . -llexcount -o "libLexcountSwift.$ext"
swiftc -O -I . -I "$shim" "$src/bench.swift" -L . -lLexcountSwift -lGenerated -llexprobe -o bench

{
    rustc --version
    swiftc --version
    python3 --version
    uname -ms
} > environment.txt
for round in 1 2 3; do
    PYTHONPATH="$out:$root/bindings/python" LEXCOUNT_LIBRARY="$out/$lib" \
        python3 "$src/bench.py" > "trial-$round.txt"
    DYLD_LIBRARY_PATH="$out" LD_LIBRARY_PATH="$out" ./bench >> "trial-$round.txt"
    grep '^# retained' "trial-$round.txt"
done
python3 - <<'PY'
from collections import defaultdict
from pathlib import Path
from statistics import median

times = defaultdict(list)
for trial in range(1, 4):
    for line in Path(f"trial-{trial}.txt").read_text().splitlines():
        if not line.startswith("#"):
            lang, case, client, _, ns = line.split()
            times[lang, case, client].append(float(ns))
for key, samples in sorted(times.items()):
    assert len(samples) == 36
    print(*key, round(median(samples)), "ns per call")
PY
