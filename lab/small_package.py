"""Export a private, standalone single-family Rust library from frozen parameters.

No fitting, references, dependencies, or downloads in the generated package.
"""

import argparse
import ast
import hashlib
import itertools
import json
import re
import struct
import subprocess
from functools import cache, lru_cache
from pathlib import Path

from profiles import PROFILES, ROOT

PARTS = ROOT / "lab/small"
TABLES = ROOT / "target/lab/boundary"
OUT = ROOT / "target/lab/small"
REPORT = ROOT / "docs/policies.json"
FAMILIES = {name: i for i, (name, _, level) in enumerate(PROFILES) if level == "exact"}
METHODS = {
    "direct": (
        "direct4",
        "light-quick-direct",
        "if n.saturating_sub(3)/2 <= 2048 {n} else {4096}",
    ),
    "fast": (
        "next_fast",
        "light-revised-machine-corrected",
        "if n.saturating_sub(3)/2 <= 1024 {n} else {2048}",
    ),
    "selective": (
        "selective",
        "light-revised-machine-selective",
        "{let cap = score::budget(n); if n.saturating_sub(6)/2 <= cap/2 {n} else {cap}}",
    ),
    "balanced": (
        "next_balanced",
        "light-revised-machine-six",
        "{let cap = score::budget(n); if n.saturating_sub(6)/2 <= cap/2 {n} else {cap}}",
    ),
}
ALL = tuple(METHODS)
TRIO = ALL[1:]
TRI = 1 << 24
SCALARS = 0x10000 - 0x800 - 128 + 0xC00
LAYOUTS = ("packed", "dense", "zeroed", "compact")


def modes_for(text):
    names = text.split("+")
    modes = tuple(m for m in ALL if m in names)
    if len(names) != len(modes):
        raise ValueError("Choose distinct modes from " + ", ".join(ALL))
    return modes


def step(mask, byte):
    """Bit i means a possible UTF-8 state with i more continuations.

    Retain a superset. Count FF padding as ASCII. Keep combinations that
    UTF-8's scalar-range restrictions on the second byte would exclude.
    """
    if 0x80 <= byte < 0xC0:
        return mask >> 1
    if not mask & 1:
        return 0
    if byte < 0x80 or byte == 0xFF:
        return 1
    if 0xC2 <= byte < 0xE0:
        return 2
    if 0xE0 <= byte < 0xF0:
        return 4
    if 0xF0 <= byte < 0xF5:
        return 8
    return 0


@cache
def intervals():
    # The first byte is the low byte of the address. Group its equal transitions.
    cut = (0, 128, 192, 194, 224, 240, 245, 255, 256)
    out = []
    for c in range(256):
        for b in range(256):
            base = (c << 16) | (b << 8)
            for a, end in itertools.pairwise(cut):
                if step(step(step(15, a), b), c):
                    start = base + a
                    if out and out[-1][1] == start:
                        start = out.pop()[0]
                    out.append((start, base + end))
    return tuple(out)


@cache
def compact_rows():
    """Partition by the two high bytes. Omit the ends of each sparse row."""
    cut = (0, 1, 129, 193, 195, 225, 241, 246, 256)
    offsets = bytearray()
    segments = []
    pos = 0
    for key in range(65536):
        b, c = key & 255, key >> 8
        spans = [
            (i, j)
            for i, j in itertools.pairwise(cut)
            if step(step(step(15, (i - 1) % 256), b), c)
        ]
        origin = 0
        if spans:
            lo, hi = spans[0][0], spans[-1][1]
            origin = pos - lo
            for i, j in spans:
                src = key * 256 + (i - 1) % 256
                segments.append((origin + i, src, j - i))
            pos += hi - lo
        offsets.extend(struct.pack("<I", origin))
    return bytes(offsets), segments, pos


def packets(data):
    """Keep the first 64 KiB plain. Pack runs in the remaining byte deltas."""
    view = memoryview(data)
    delta = data[:65536] + bytes(
        (x - y) & 255 for x, y in zip(view[65536:], view[:-65536], strict=True)
    )
    out = bytearray()

    def literal(start, end):
        for i in range(start, end, 128):
            chunk = delta[i : min(i + 128, end)]
            out.append(len(chunk) - 1)
            out.extend(chunk)

    pos = 0
    for run in re.finditer(rb"(.)\1{2,129}", delta, re.DOTALL):
        literal(pos, run.start())
        length = run.end() - run.start()
        out.extend((128 + length - 3, delta[run.start()]))
        pos = run.end()
    literal(pos, len(delta))
    return bytes(out)


@lru_cache(maxsize=2)
def encode(data, layout):
    if layout == "dense":
        return data
    if layout == "packed":
        return packets(data)
    if layout == "compact":
        _, segments, length = compact_rows()
        out = bytearray(length)
        for dest, src, size in segments:
            out[dest : dest + size] = data[src : src + size]
    elif layout == "zeroed":
        out = bytearray(TRI)
        for start, end in intervals():
            out[start:end] = data[start:end]
    else:
        raise ValueError(layout)
    return bytes(out)


@cache
def hashes():
    return json.loads(REPORT.read_bytes())["parameters"]


def table(family, filename, reference, size):
    path = TABLES / f"{filename}-{family}.bin"
    data = path.read_bytes()
    if (
        len(data) != size
        or hashlib.sha256(data).hexdigest() != hashes()[family][reference]
    ):
        raise ValueError(f"Unexpected data in {path}")
    return data


@cache
def weights():
    raw = (ROOT / "src/weights.rs").read_text().split("= ", 1)[1]
    return ast.literal_eval(re.sub(r"//[^\n]*", "", raw).strip().rstrip(";"))


def run_rates(i):
    if len(weights()) != len(PROFILES) or len(weights()[i]) != 528:
        raise ValueError("Recheck the repeat-rate layout")
    rates = [(x * 768 + 2048) // 4096 for x in weights()[i][316:444]]
    raw = (ROOT / "src/v2/runs.bin").read_bytes()
    if len(raw) != len(PROFILES) * SCALARS:
        raise ValueError("Recheck the Unicode rate layout")
    return {
        "ascii.bin": struct.pack("<128H", *rates),
        "unicode.bin": raw[i * SCALARS : (i + 1) * SCALARS],
    }


def parameters(family, modes, layout):
    files = run_rates(FAMILIES[family])
    if layout == "compact":
        files["rows.bin"] = compact_rows()[0]
    ext = "pack" if layout == "packed" else "bin"
    if "direct" in modes:
        raw = table(family, "quick-direct", "quick-direct", TRI)
        files["direct." + ext] = encode(raw, layout)
    if set(modes) & set(TRIO):
        raw = table(family, "machine-corrected", "corrected.bin", TRI + (1 << 20))
        files["base." + ext] = encode(raw[:TRI], layout)
        files["four.bin"] = raw[TRI:]
    if {"selective", "balanced"}.intersection(modes):
        files["six.bin"] = table(family, "machine-delta", "extra.bin", 1 << 22)
    return files


def aliases(family):
    raw = (ROOT / "src/catalog.rs").read_text()
    names = [
        name
        for name, i in re.findall(r'\("([^"]+)", (\d+)\)', raw)
        if int(i) == FAMILIES[family]
    ]
    if family not in names or PROFILES[FAMILIES[family]][1].lower() not in names:
        raise ValueError(f"Recheck aliases for {family}")
    return "\n".join(names) + "\n"


def formatted(raw):
    return subprocess.run(
        ["rustfmt", "--edition", "2024", "--emit", "stdout"],
        input=raw.encode(),
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def api(modes):
    def dispatch(code):
        if len(modes) == 1:
            return code(modes[0])
        rows = [f"Mode::{m.title()} => {code(m)}," for m in modes]
        return "match self.0 {\n" + "\n".join(rows) + "\n}"

    def meta(m):
        _, label, budget = METHODS[m]
        return f'("{m}", "{label}", {budget})'

    decl, field, default, switch = "", "()", "()", ""
    if len(modes) > 1:
        options = ", ".join(m.title() for m in modes)
        preferred = next(m for m in ("selective", "balanced", "fast") if m in modes)
        decl = f"#[derive(Clone, Copy)] pub enum Mode {{ {options} }}"
        field, default = "Mode", f"Mode::{preferred.title()}"
        switch = "pub fn with_mode(self, mode:Mode) -> Self { Self(mode) }"
    raw = (PARTS / "api.rs").read_text()
    return formatted(
        raw
        + f"""
{decl}

#[derive(Clone, Copy)]
pub struct Estimator({field});

impl Estimator {{
    /// Resolve a known family or model once, before counting.
    pub fn new(model: &str) -> Option<Self> {{
        include_str!("aliases.txt").lines().any(|s| s.eq_ignore_ascii_case(model))
            .then_some(Self({default}))
    }}

    {switch}

    #[inline]
    pub fn tokens(&self, text:&str) -> u64 {{
        {dispatch(lambda m: f"score::{m}(text)")}
    }}

    pub fn estimate(&self, text:&str) -> Estimate {{
        let n = text.len();
        let (mode, method, sampled_bytes) = {dispatch(meta)};
        Estimate {{
            tokens:self.tokens(text), family:FAMILY, quality:"estimate", mode, method,
            sampled_bytes, total_bytes:n
        }}
    }}
}}
"""
    )


def scoring(family, modes, layout):
    files = ["common"]
    if set(modes).intersection(("direct", "fast", "selective")):
        files.append("pairs")
    statics = []
    if "direct" in modes:
        files.append("direct")
        statics.append("direct")
    if set(TRIO).intersection(modes):
        files.append("base")
        statics.append("base")
    if "fast" in modes:
        files.append("fast")
    if set(modes).intersection(("balanced", "selective")):
        files.append("wide")
    files.extend(m for m in ("selective", "balanced") if m in modes)
    variable = str(family in ("glm4", "glm5")).lower()
    parts = [f"const VARIABLE_DIGITS: bool = {variable};"]
    for name in statics:
        path = f'"{name}.bin"'
        if layout == "packed":
            path = f'concat!(env!("OUT_DIR"), "/{name}.bin")'
        size = str(compact_rows()[2]) if layout == "compact" else "1 << 24"
        parts.append(f"static {name.upper()}: &[u8;{size}] = include_bytes!({path});")
    parts.extend((PARTS / f"{name}.rs").read_text() for name in files)
    raw = "\n\n".join(parts)
    if layout == "compact":
        raw = raw.replace("[x as usize & 0xff_ffff]", "[slot(x)]")
        raw += "\n" + (PARTS / "compact.rs").read_text()
    return formatted(raw)


def manifest(family, modes):
    return f"""[package]
name = "tocolo-light-small-{family.replace(".", "-")}-{"-".join(modes)}"
version = "0.0.0"
edition = "2024"
rust-version = "1.91"
license = "MIT"
description = "Private Tocolo Light raw-text estimator experiment"
publish = false

[lib]
name = "light_text"

[workspace]
resolver = "3"
"""


def readme(family, modes, layout):
    method = next(m for m in ("selective", "balanced", "fast", "direct") if m in modes)
    packed = (
        "The build script restores dense byte tables once, on the build host."
        if layout == "packed"
        else "The byte tables are included directly."
    )
    return f"""# Tocolo Light single-family experiment

This is a private measurement build for `{family}`. The available methods are
{", ".join(modes)}. The example uses {method}.

```rust
use light_text::Estimator;
let counter = Estimator::new("{family}").unwrap();
let result = counter.estimate("Please summarize this document.");
assert_eq!(result.quality, "estimate");
```

Use `tokens` for a bare count. Estimates cover UTF-8 text only. They exclude
chat formatting, tools and non-text media. Check an exact count before
enforcing any hard limit. See `src/aliases.txt` for the accepted model IDs.

Run `cargo test --offline --release` to exercise the package.
{packed}
No external tokenizer, network connection or runtime initialization is required.
See the parent Tocolo Light lab for calibration and validation details.
"""


def prepare(dest, family, modes, layout="packed"):
    if dest.exists():
        raise FileExistsError(dest)
    if modes_for("+".join(modes)) != modes:
        raise ValueError("Use the canonical order")
    blobs = parameters(family, modes, layout)
    files = {
        "Cargo.toml": manifest(family, modes).encode(),
        "README.md": readme(family, modes, layout).encode(),
        "src/family.txt": family.encode(),
        "src/aliases.txt": aliases(family).encode(),
        "src/lib.rs": api(modes),
        "src/score.rs": scoring(family, modes, layout),
        "tests/smoke.rs": (PARTS / "smoke.rs").read_bytes(),
        **{k: (ROOT / k).read_bytes() for k in ("LICENSE", "NOTICE")},
        **{"src/" + k: v for k, v in blobs.items()},
    }
    if layout == "packed":
        files["build.rs"] = (PARTS / "build.rs").read_bytes()
    dest.mkdir(parents=True)
    for name, data in files.items():
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=dest, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("modes", type=modes_for, help="Join modes with +")
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=LAYOUTS, default="packed")
    args = parser.parse_args()
    prepare(args.output, args.family, args.modes, args.layout)
