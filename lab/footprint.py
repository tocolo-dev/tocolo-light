"""Separate checkout, archive, binary and materialized scoring-table sizes."""

import argparse
import subprocess
import tarfile
import zipfile
import zlib

from adapter_benchmark import DIR
from boundary_labels import OUT
from boundary_report import export
from panel_benchmark import ALL, EXACT
from profiles import BASE, PROFILES, REF, ROOT

REPORT = ROOT / "docs/footprint.json"
SNAPSHOT = "d2594de"


def tree(rev):
    obj = subprocess.check_output(
        ["git", "rev-parse", rev], text=True, cwd=ROOT
    ).strip()
    raw = subprocess.check_output(["git", "ls-tree", "-r", "-l", "-z", obj], cwd=ROOT)
    files = [a.split(b"\t", 1) for a in raw.split(b"\x00") if a]
    sizes = {p: int(header.split()[-1]) for header, p in files if b" blob " in header}
    return {
        "commit": obj,
        "tracked_bytes": sum(sizes.values()),
        "files": len(sizes),
        "src_bytes": sum(n for p, n in sizes.items() if p.startswith(b"src/")),
    }


def archive(file):
    if file.suffix in (".whl", ".zip"):
        with zipfile.ZipFile(file) as z:
            files = {v.filename: v.file_size for v in z.infolist() if not v.is_dir()}
    else:
        with tarfile.open(file, "r:gz") as z:
            files = {v.name: v.size for v in z if v.isfile()}
    return {
        "archive_bytes": file.stat().st_size,
        "unpacked_bytes": sum(files.values()),
        "large_files": {k: v for k, v in files.items() if v > 250000},
    }


def sizes(files):
    raw = 0
    # Independently compress each component. This is a storage estimate only.
    compressed = 0
    for file in files:
        b = file.read_bytes()
        raw += len(b)
        compressed += len(zlib.compress(b, 6))
    return {"raw_bytes": raw, "zlib6_bytes": compressed}


def layouts():
    result = {}
    for name in (
        "stride3",
        "direct8",
        "corrected8",
        "pairs",
        "pooled",
        "compact",
        "split",
    ):
        shared = sizes([OUT / "compact-context.bin"] if name == "pooled" else [])
        rows = [sizes([OUT / f"{name}-{PROFILES[i][0]}.bin"]) for i in ALL]
        result[name] = {
            "per_family_bytes": rows[0]["raw_bytes"],
            "shared_bytes": shared["raw_bytes"],
            **{
                key: {
                    metric: sum(rows[i][metric] for i in group) + shared[metric]
                    for metric in shared
                }
                for key, group in (
                    ("o200k", (0,)),
                    ("exact_19", EXACT),
                    ("all_26", ALL),
                )
            },
        }
        assert all(r["raw_bytes"] == rows[0]["raw_bytes"] for r in rows)
    return result


def report():
    dist = ROOT / "dist"
    files = [
        *dist.glob("*cp310-abi3*.whl"),
        *dist.glob("*.tgz"),
        *dist.glob("v2-preview/*.crate"),
        *dist.glob("v2-preview/*-macosx*.zip"),
        *(REF / "dist").glob("*cp310-abi3*.whl"),
        *(REF / "dist").glob("*.tgz"),
    ]
    assert len(files) == 6
    py = DIR / "tocolo_light"
    return {
        "trees": {"light": tree(SNAPSHOT), "tocolo": tree(BASE)},
        "archives": {f.name: archive(f) for f in sorted(files)},
        "lab_v2_native": sizes([py / "libtocolo_light.dylib"]),
        "lab_v2_python_payload": sizes(
            [
                py / v
                for v in (
                    "__init__.py",
                    "_accelerator.abi3.so",
                    "libtocolo_light.dylib",
                )
            ]
        ),
        "lab_v2_wasm": sizes([DIR / "core.wasm"]),
        "v2_tables": sizes(sorted((ROOT / "src/v2").glob("*.bin"))),
        "fast_o200k_rows": sizes([DIR / "o200k.bin"]),
        "experimental_tables": layouts(),
        "zlib": zlib.ZLIB_RUNTIME_VERSION,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable validation checks")
    options = cli.parse_args()
    export(REPORT, report(), options.check)
