#!/usr/bin/env bash
# Opt-in CPython experiment. Keep the extension and Cargo metadata out of packages.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$src/../../.." && pwd)
out="$root/target/pyo3"
export CARGO_TARGET_DIR="$out/cargo"
export PYO3_PYTHON="$(command -v python3)"
export PYO3_BUILD_EXTENSION_MODULE=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out/probe"
cd "$out/probe"
if [[ ! -f Cargo.lock ]]; then cp "$root/Cargo.lock" .; fi
cp "$src/probe.rs" .
cat >Cargo.toml <<'TOML'
[package]
name = "lexpyprobe"
version = "0.0.0"
edition = "2024"
publish = false
[workspace]
[dependencies]
lexcount = { path = "../../..", features = ["ffi","parallel"] }
pyo3 = { version = "=0.30.1", features = ["abi3-py310"] }
[lib]
crate-type = ["cdylib"]
path = "probe.rs"
[profile.release]
lto = "thin"
strip = "symbols"
TOML
case "$(uname -s)" in
  Darwin)
    cargo rustc --release --lib -- -C link-arg=-undefined -C link-arg=dynamic_lookup
    lib=liblexpyprobe.dylib ;;
  Linux)
    cargo build --release --lib
    lib=liblexpyprobe.so ;;
  *) echo "Requires macOS or Linux" >&2; exit 1 ;;
esac
cd "$out"
cp "cargo/release/$lib" lexpyprobe.abi3.so
export PYTHONPATH="$root/bindings/python:$out" LEXCOUNT_LIBRARY="$out/lexpyprobe.abi3.so"
python3 "$src/measure.py" --check
python3 "$src/check.py" | tee check.txt
for i in 1 2 3; do python3 "$src/measure.py" >"trial-$i.txt"; done
python3 "$src/summarize.py" | tee results.txt
