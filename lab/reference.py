"""Export and build Tocolo under target/, never inside a sibling checkout."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from profiles import BASE, PROFILES, REF, ROOT


def prepare():
    if REF.is_symlink() or (REF / ".git").exists():
        raise ValueError("Expected an isolated source export under target/reference")
    if not REF.exists():
        REF.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=REF.parent) as tmp:
            archive_path = Path(tmp) / "base.tar"
            subprocess.run(
                ["git", "archive", "--output", archive_path, BASE], cwd=ROOT, check=True
            )
            with tarfile.open(archive_path) as archive:
                archive.extractall(Path(tmp) / "export", filter="data")
            (Path(tmp) / "export").rename(REF)
    source = ROOT / "lab/oracle.rs"
    target = REF / "examples/light_oracle.rs"
    if not target.exists() or target.read_bytes() != source.read_bytes():
        shutil.copyfile(source, target)
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--example",
            "light_oracle",
            "--no-default-features",
            "--features",
            "bundled-openai,portable-spm,fs,simd",
        ],
        cwd=REF,
        check=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(REF / "target")),
    )


def copy_assets(directory, profiles):
    models = {m["id"]: m for m in json.loads((REF / "data/models.json").read_bytes())}
    artifacts = json.loads((REF / "data/artifacts.json").read_bytes())
    cache = ROOT / "target/assets"
    cache.mkdir(exist_ok=True)
    for _, model, _ in profiles:
        if name := models[model].get("artifact"):
            sha = artifacts[name]["sha256"]
            target = cache / sha
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                    sys.exit(f"Corrupt cached artifact: {name}")
            else:
                if not directory:
                    sys.exit(f"Supply --assets PATH containing {name} ({sha})")
                src = Path(directory) / sha
                if hashlib.sha256(src.read_bytes()).hexdigest() != sha:
                    sys.exit(f"Unexpected digest for {name}")
                shutil.copyfile(src, target)


def oracle(profiles=PROFILES):
    return [
        str(REF / "target/release/examples/light_oracle"),
        *[f"{quality}={model}" for _, model, quality in profiles],
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", help="read-only source of SHA-256-named pinned artifacts"
    )
    parser.add_argument(
        "--bundled", action="store_true", help="use just the first four profiles"
    )
    args = parser.parse_args()
    prepare()
    rows = PROFILES[:4] if args.bundled else PROFILES
    copy_assets(args.assets, rows)
    subprocess.run(
        oracle(rows),
        env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
        input=b'"hello world"\n',
        check=True,
    )
