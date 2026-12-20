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


def csv_out(name, rows, folder=REPORT):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def json_out(path, obj):
    put(path, (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode())


def worker(name, main, transform):
    folder = LAB / name
    manifest = (PROJECT / "Cargo.toml").read_text().split("[workspace]")[0]
    put(folder / "core/Cargo.toml", manifest.encode())
    for p in (PROJECT / "build.rs", *(PROJECT / "src").rglob("*")):
        if p.is_file():
            path = p.relative_to(PROJECT)
            raw = p.read_bytes()
            if p.suffix == ".rs":
                raw = transform(str(path), raw.decode()).encode()
            put(folder / "core" / path, raw)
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
