"""Assemble isolated Rust workers from tracked source and pinned local archives."""

import hashlib
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / "target/climb"
FIELD = OUT / "field"
PIN = "727ecc034567bf57aceb989735b300f9329d9856"
CONTROL = "5c4fcc53372a5581528a3b022edf5e8b21aef47b"
EXPORT = "2bc4d04b4ebb2ad5756df3a6382cca757a8744a4abcb1e01042d2d21a5582770"


def verify_export():
    """Check every file of the isolated git archive, including its file name."""
    root = PROJECT / "target/reference"
    h = hashlib.sha256()
    for name in sorted(
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
    ):
        h.update(
            name.encode() + b"\0" + hashlib.sha256((root / name).read_bytes()).digest()
        )
    if h.hexdigest() != EXPORT:
        raise ValueError(f"Expected a clean git archive of {PIN} under {root}")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def control(relative, revision=CONTROL):
    """Use the original worker sources when reproducing primary timings."""
    return subprocess.check_output(
        ["git", "show", f"{revision}:{relative}"], cwd=PROJECT
    )


def put(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file() or p.read_bytes() != content:
        p.write_bytes(content)


def build():
    verify_export()
    # The v2 pre-release policies are replayed in a separate crate. Do
    # not change the package or features in either original worktree.
    legacy = Path(os.environ["REVIEW_CACHE"]).resolve() / "policies"
    reference = PROJECT / "target/reference"
    for folder in (reference, legacy):
        if not (folder / "Cargo.toml").is_file():
            raise ValueError(f"Missing pinned reference at {folder}")
    package = (PROJECT / "Cargo.toml").read_bytes().partition(b"[workspace]")[0]
    core = OUT / "bench-core"
    put(core / "Cargo.toml", package)
    for p in (PROJECT / "build.rs", *(PROJECT / "src").rglob("*")):
        if p.is_file():
            raw = p.read_bytes()
            if p.name == "segmented.rs":
                continue
            if p.relative_to(PROJECT).as_posix() in {
                "src/v3/mod.rs",
                "src/v3/experimental.rs",
                "src/v3/specialized.rs",
            }:
                raw = control(p.relative_to(PROJECT).as_posix())
            if p == PROJECT / "src/v3/mod.rs":
                raw += b"\n#[allow(missing_docs)]\npub mod indexed;\n"
            put(core / p.relative_to(PROJECT), raw)
    put(core / "src/v3/indexed.rs", control("lab/climb/indexed.rs"))
    manifest = f"""[workspace]
[package]
name="shootout"
version="0.0.0"
edition="2024"
publish=false
[dependencies]
light={{package="tocolo-light",path="../bench-core",default-features=false,features=["experimental"]}}
legacy={{package="policy-light",path={str(legacy)!r}}}
tocolo={{path="../../reference",default-features=false,features=["bundled-openai","portable-spm","fs","simd","parallel"]}}
serde_json="1"
[profile.release]
lto="thin"
strip="symbols"
"""
    put(FIELD / "Cargo.toml", manifest.encode())
    put(FIELD / "Cargo.lock", (HERE / "Cargo.lock").read_bytes())
    put(FIELD / "src/main.rs", (HERE / "throughput.rs").read_bytes())
    put(FIELD / "src/metered.rs", (PROJECT / "lab/metered.rs").read_bytes())
    for name in ("revised.rs", "preview.rs"):
        source = (
            (PROJECT / "lab" / name)
            .read_bytes()
            .replace(b"tocolo_light::", b"legacy::")
        )
        put(FIELD / "src" / name, source)
    source = (
        (HERE / "workloads.rs")
        .read_bytes()
        .replace(b"mod metered;", b'#[path = "../metered.rs"] mod metered;')
    )
    put(FIELD / "src/bin/reuse.rs", source)
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--offline", "-j1", "--bins"],
        cwd=FIELD,
        check=True,
    )
    for exe in ("shootout", "reuse"):
        print(exe, digest(FIELD / "target/release" / exe))


if __name__ == "__main__":
    build()
