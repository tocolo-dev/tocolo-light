"""Import each private ZIP in a separate crate and replay frozen Rust counts."""

import argparse
import json
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

import policy_benchmark as study
import preview
import preview_archive
import preview_catalog
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from language_report import read_predictions
from panel_references import model
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/archive-check.json"
CLIENT = ROOT / "lab/archive_consumer.rs"


def payload(group, i, snapshot):
    family = PROFILES[i][0]
    files = study.paths(group)
    texts = [s for file in files for s in json.loads(file.read_bytes())]
    hashes = {f.name: digest(f) for f in files}
    assert snapshot["inputs"][group] == hashes
    z = read_predictions(
        study.DIR / f"{group}-{i}.bin",
        study.OPS,
        snapshot["parameters"][family],
        hashes,
        len(texts),
    )
    fast = z[study.OPS.index("next_fast")]
    balanced = z[study.OPS.index("next_balanced")]
    data = bytearray(struct.pack("<I", len(texts)))
    for text, a, b in zip(texts, fast, balanced, strict=True):
        raw = text.encode()
        data += struct.pack("<I", len(raw))
        data += raw
        data += struct.pack("<II", a, b)
    return data, len(texts)


def run(i, snapshot, groups):
    row = preview_catalog.verify(i)
    family = row["family"]
    path = preview_catalog.DIR / row["archive"]
    result = {"archive": row["sha256"], "verified_texts": {}}
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as folder:
        root = Path(folder)
        # Copy only the verified source list, using locally chosen paths.
        with zipfile.ZipFile(path) as z:
            for key, expected in preview_archive.contents(i, candidate=True).items():
                target = root / "package" / key
                target.parent.mkdir(parents=True, exist_ok=True)
                raw = z.read("package/" + key)
                assert raw == expected
                target.write_bytes(raw)
        project = root / "consumer"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(preview_archive.CONSUMER)
        (project / "src/main.rs").write_bytes(CLIENT.read_bytes())
        subprocess.run(
            ["cargo", "build", "--offline", "--release", "--quiet"],
            cwd=project,
            check=True,
        )
        if i == 0:
            subprocess.run(
                [
                    "cargo",
                    "clippy",
                    "--offline",
                    "--locked",
                    "--release",
                    "--no-deps",
                    "--",
                    "-D",
                    "warnings",
                ],
                cwd=project,
                check=True,
            )
        exe = project / "target/release/check-preview"
        for group in groups:
            data, size = payload(group, i, snapshot)
            response = subprocess.check_output([exe, model(i)], input=data, cwd=project)
            assert response == f"{family} {size}\n".encode()
            result["verified_texts"][group] = size
            print(family, group, size, "verified", flush=True)
    return result


def report(sample):
    snapshot = study.check_frozen()
    groups = ("confirm",) if sample else study.GROUPS
    families = (0,) if sample else EXACT
    result = {
        "consumer": digest(CLIENT),
        "driver": digest(Path(__file__)),
        "reference": snapshot["reference"],
        "inputs": {g: snapshot["inputs"][g] for g in groups},
        "cases": {PROFILES[i][0]: run(i, snapshot, groups) for i in families},
    }
    assert snapshot == study.check_frozen()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    opt = cli.add_mutually_exclusive_group()
    opt.add_argument(
        "--smoke",
        action="store_true",
        help="Use the earlier complex inputs in o200k only",
    )
    opt.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    result = report(args.smoke)
    if not args.smoke:
        export(REPORT, result, args.check)
