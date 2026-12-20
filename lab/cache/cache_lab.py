"""Shared paths for the compact estimator lab. All generated workers are private."""

import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "climb"))
from build import OUT, PROJECT, put

LAB = OUT / "cache"
TRAIN = LAB / "train"
PILOT = (0, 5, 8, 11)
GROUPS = ("short_commands", "short_clinc", "short_prompts", "short_mixed")
REPORT = HERE / "results"
CONTROL = "28e6a8fc77f57f3a58e81572d363436b1557eebd"


def original(path):
    """Reproduce the unmodified Segmented benchmark before the new shared core."""
    return subprocess.check_output(["git", "show", f"{CONTROL}:{path}"], cwd=PROJECT)


def csv_out(name, rows, folder=REPORT):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_out(path, obj):
    put(path, (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode())


def export_core(folder, transform):
    manifest = (PROJECT / "Cargo.toml").read_text().split("[workspace]")[0]
    put(folder / "core/Cargo.toml", manifest.encode())
    for p in (PROJECT / "build.rs", *(PROJECT / "src").rglob("*")):
        if p.is_file():
            path = p.relative_to(PROJECT)
            # These historical workers predate the streaming API. Some
            # transforms read every module from a pinned git revision.
            if path.as_posix() == "src/v3/pair128_stream.rs":
                continue
            raw = (
                original(path)
                if str(path)
                in {"src/v3/segmented.rs", "src/v3/mod.rs", "src/v3/experimental.rs"}
                else p.read_bytes()
            )
            if p.suffix == ".rs":
                raw = transform(str(path), raw.decode()).encode()
            put(folder / "core" / path, raw)


def worker(name, main, transform):
    folder = LAB / name
    export_core(folder, transform)
    cargo = """[workspace]
[package]
name="climb"
version="0.0.0"
edition="2024"
publish=false
[dependencies]
light={package="tocolo-light",path="core",default-features=false,features=["experimental"]}
serde_json="1"
[profile.release]
lto="thin"
strip="symbols"
"""
    put(folder / "Cargo.toml", cargo.encode())
    put(folder / "src/main.rs", main.encode())
    subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=folder, check=True)
    subprocess.run(
        ["cargo", "build", "-j1", "--release", "--offline", "--locked"],
        cwd=folder,
        check=True,
    )
    return folder / "target/release/climb"
