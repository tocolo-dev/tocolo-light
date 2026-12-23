"""Fetch pinned build-only inputs for CI. Nothing here runs at package import."""

import argparse
import hashlib
import platform
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "target/ci-tools"

TOOLS = {
    "typescript": (
        "https://registry.npmjs.org/typescript/-/typescript-5.9.3.tgz",
        "10e108c9cf7d5f2879053dff18515fb405abf2ccef63eaaf017d9c571687a1d3",
    ),
    "playwright": (
        "https://registry.npmjs.org/playwright-core/-/playwright-core-1.58.2.tgz",
        "50e358de81526d5b20ce75a89c96bdc50ae653f077bbc834ada26d92046ce713",
    ),
    "jna": (
        "https://repo.maven.apache.org/maven2/net/java/dev/jna/jna-jpms/5.19.1/jna-jpms-5.19.1.jar",
        "e97c386ab443531e93b354d561fd61e553ceba5909c156f9c6f19647763f2485",
    ),
}

# Official channel manifest for 1.100.1, in the same order as RUST_COMPONENTS.
# https://static.rust-lang.org/dist/2026-11-27/channel-rust-stable.toml
RUST_VERSION = "1.100.1"
RUST_COMPONENTS = ("cargo", "rustc", "rust-std")
RUST_HASHES = {
    "x86_64": (
        "f0a81f7ea2e3238e85fadb3b9f5bc03111ed368697a04dd350567f6ed836d638",
        "e8e8f0a79da23a7526aea34f2da59e96ea8f51e4ef5e5a3831f71f41e63a495e",
        "27c6ff8ce7d6a968dc98c74e0c214a92a1e7b61d7c2b027189040bc649a4bdc1",
    ),
    "aarch64": (
        "c1996df187de68a3b637a211424ad17988c78eed483199067333081f38989ee9",
        "1c195c642704e29d908f784e4df6b3fd90bc792f8ac8a1b222b1dfa36c8f9e40",
        "0d3133492cb063e54073458f05dc59d7ec05a944f6942f47854b6aef74b6ec26",
    ),
}


def verified_file(url, digest):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            download = Path(tmp) / "download"
            with urllib.request.urlopen(url, timeout=90) as response, download.open("wb") as out:
                shutil.copyfileobj(response, out)
            download.replace(path)
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise SystemExit(f"SHA-256 mismatch for {path.name}")
    print(f"Verified {path.name}")
    return path


def manylinux_rust():
    # The wheel image has GNU tar and no preinstalled Rust. Install only
    # the compiler, std and Cargo into this job's target directory.
    arch = platform.machine()
    if platform.system() != "Linux" or arch not in RUST_HASHES:
        raise SystemExit("Expected a Linux x86_64 or aarch64 builder")
    triple = f"{arch}-unknown-linux-gnu"
    dest = CACHE / "rust"
    dest.mkdir(parents=True, exist_ok=True)
    for name, digest in zip(RUST_COMPONENTS, RUST_HASHES[arch], strict=True):
        stem = f"{name}-{RUST_VERSION}-{triple}"
        file = verified_file(f"https://static.rust-lang.org/dist/2026-11-27/{stem}.tar.xz", digest)
        component = f"{name}-{triple}" if name == "rust-std" else name
        subprocess.run(
            ["tar", "-xf", file, "--strip-components=2", "-C", dest, f"{stem}/{component}"],
            check=True,
        )
    for name in ("rustc", "cargo"):
        subprocess.run([dest / "bin" / name, "--version"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=[*TOOLS, "manylinux-rust"])
    args = parser.parse_args()
    if args.tool == "manylinux-rust":
        manylinux_rust()
    else:
        verified_file(*TOOLS[args.tool])
