"""Build the independent short-text experiment inside the ignored lab directory."""

import subprocess

from alternatives import CRATE as VARIANTS
from build import HERE, OUT, PROJECT, put, verify_export

CRATE = OUT / "segments"
EXE = CRATE / "target/release/climb"


def build():
    verify_export()
    source = OUT / "bench-core"
    core = OUT / "short-core"
    put(core / "Cargo.toml", (source / "Cargo.toml").read_bytes())
    for p in (PROJECT / "build.rs", *(PROJECT / "src").rglob("*")):
        if p.is_file():
            raw = p.read_bytes()
            if p == PROJECT / "src/v3/mod.rs":
                raw += b"\n#[allow(missing_docs)] pub mod packed;\n"
            put(core / p.relative_to(PROJECT), raw)
    put(
        core / "src/v3/packed.rs",
        (HERE / "indexed.rs").read_bytes() + b"\npub mod segments;\n",
    )
    put(core / "src/v3/packed/segments.rs", (HERE / "segments.rs").read_bytes())
    for name in ("Cargo.toml", "Cargo.lock"):
        manifest = (
            (VARIANTS / name)
            .read_text()
            .replace('"sweep"', '"climb"')
            .replace("../other-core", "../short-core")
        )
        put(CRATE / name, manifest.encode())
    put(CRATE / "src/main.rs", (HERE / "short.rs").read_bytes())
    put(CRATE / "src/metered.rs", (PROJECT / "lab/metered.rs").read_bytes())
    subprocess.run(
        [
            "cargo",
            "build",
            "-j1",
            "--locked",
            "--offline",
            "--release",
            "--bin",
            "climb",
        ],
        cwd=CRATE,
        check=True,
    )


if __name__ == "__main__":
    build()
