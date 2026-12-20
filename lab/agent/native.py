"""Build the isolated Rust replay harness with exact dependency versions."""

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "climb"))
import pair_check
from build import put, verify_export
from cache_lab import export_core
from traces import HERE, LAB

CRATE = LAB / "agent-worker"
EXE = CRATE / "target/release/cascade"
MANIFEST = """[workspace]
[package]
name="agent-replay"
version="0.0.0"
edition="2024"
publish=false
[[bin]]
name="cascade"
path="src/main.rs"
[dependencies]
light={package="tocolo-light",path="core",default-features=false,features=["experimental"]}
tocolo={path="../../../reference",default-features=false,features=["bundled-openai","portable-spm","fs","simd","parallel"]}
tokenizers={version="=1.0.0",features=["regex"]}
serde_json="1"
sha2="0.11"
rayon="1"
[profile.release]
lto="thin"
strip="symbols"
"""


def source(path, src):
    text = pair_check.source(path, src)
    if path == "src/v3/mod.rs":
        text += "\n#[allow(missing_docs)]\npub mod append;\n"
    return text


def stage():
    verify_export()
    export_core(CRATE, source)
    put(CRATE / "core/src/v3/append.rs", (HERE / "state.rs").read_bytes())
    put(CRATE / "src/main.rs", (HERE / "replay.rs").read_bytes())
    put(CRATE / "src/checks.rs", (HERE / "checks.rs").read_bytes())
    put(CRATE / "Cargo.toml", MANIFEST.encode())


def cargo(*args):
    subprocess.run(["cargo", *args], cwd=CRATE, check=True)


def build():
    stage()
    put(CRATE / "Cargo.lock", (HERE / "Cargo.lock").read_bytes())
    flags = ["--release", "--locked", "--offline", "-j1"]
    cargo("clippy", *flags, "--all-targets", "--", "-D", "warnings")
    cargo("test", *flags, "--bin", "cascade")
    cargo("build", *flags, "--bin", "cascade")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "lock"))
    if ap.parse_args().op == "lock":
        stage()
        cargo("generate-lockfile", "--offline")
        put(HERE / "Cargo.lock", (CRATE / "Cargo.lock").read_bytes())
    else:
        build()
