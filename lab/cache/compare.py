"""Build a standalone locked Rust comparison against the isolated Tocolo export."""

import argparse
import subprocess

from build import put, verify_export
from cache_lab import HERE, LAB

CRATE = LAB / "compare"
EXE = CRATE / "target/release/cascade"
METHODS = ("regular", "compact", "segmented", "sel", "sampled", "bytes4", "chars4")


def build(folder=CRATE, main=None, *, rayon=False, jobs=1):
    verify_export()
    manifest = """[workspace]
[package]
name="climb"
version="0.0.0"
edition="2024"
publish=false
[[bin]]
name="cascade"
path="src/main.rs"
[dependencies]
light={package="tocolo-light",path="../../../..",default-features=false,features=["experimental"]}
tocolo={path="../../../reference",default-features=false,features=["bundled-openai","portable-spm","fs","simd","parallel"]}
serde_json="1"
[profile.release]
lto="thin"
strip="symbols"
"""
    if main is not None:
        manifest = manifest.replace('path="../../../.."', 'path="core"')
    lock = (HERE / "Cargo.lock").read_text()
    if rayon:
        manifest = manifest.replace("[dependencies]", '[dependencies]\nrayon="1"')
        marker = 'name = "climb"\nversion = "0.0.0"\ndependencies = [\n'
        assert lock.count(marker) == 1
        lock = lock.replace(marker, marker + ' "rayon",\n')
    put(folder / "Cargo.toml", manifest.encode())
    put(folder / "Cargo.lock", lock.encode())
    put(
        folder / "src/main.rs",
        (HERE / "compare.rs").read_bytes() if main is None else main.encode(),
    )
    flags = [f"-j{jobs}", "--release", "--offline", "--locked", "--bin", "cascade"]
    subprocess.run(["cargo", "build", *flags], cwd=folder, check=True)
    subprocess.run(
        ["cargo", "clippy", *flags, "--", "-D", "warnings"], cwd=folder, check=True
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
