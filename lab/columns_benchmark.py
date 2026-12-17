"""Measure multi-family lookup and distinguish switching from scoring all families."""

import argparse
import json
import subprocess

import field_benchmark as field
import numpy as np
import preview
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export, validate
from energy import (
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    worker,
)
from energy_report import timing
from field_report import load
from profiles import PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE

DIR = OUT / "columns"
NATIVE = OUT / "columns-native"
REPORT = ROOT / "docs/columns.json"
SNAPSHOT = DIR / "validation.json"
ORDER = (*REPRESENTATIVE, *(i for i in EXACT if i not in REPRESENTATIVE))
WIDTHS = (1, 4, 8, 16, 19)
JOBS = (
    *((n, "transfer") for n in WIDTHS),
    *((n, group) for n in (4, 19) for group in ("field", "syntax", "128000")),
)
MODES = ("fast", "balanced")
OPS = tuple(
    f"{op}_{k}"
    for op in ("rotating", "grouped", "serial", "one", "four")
    for k in MODES
)


def names(n):
    return [PROFILES[i][0] for i in ORDER[:n]]


def path(n):
    return DIR / f"tables-{n}.bin"


def transpose(files, dest):
    # Shape each column from a single-family table. Group the three
    # addresses separately and write just one copy of the shared tags.
    n = len(files)
    cols = 19 << 20
    out = np.memmap(dest, mode="w+", dtype="u1", shape=(n * cols + (2 << 20),))
    matrix = out[: n * cols].reshape(cols, n)
    tags = out[n * cols :]
    for j, row in enumerate(files):
        primary = np.fromfile(row["corrected.bin"], "u1")
        extra = np.fromfile(row["extra.bin"], "u1").reshape(-1, 2)
        if j == 0:
            tags[:] = extra[:, 0]
        else:
            np.testing.assert_array_equal(tags, extra[:, 0])
        matrix[: len(primary), j] = primary
        matrix[len(primary) :, j] = extra[:, 1]
        np.testing.assert_array_equal(matrix[: len(primary), j], primary)
        np.testing.assert_array_equal(matrix[len(primary) :, j], extra[:, 1])
    out.flush()


def build():
    light = private_crate(
        NATIVE,
        boundary=True,
        modules=("six", "fold", "columns"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    return native(
        False, folder=NATIVE, light=light, source="columns_bench.rs", reference=False
    )


def assemble():
    for i in ORDER:
        preview.verify(i, revised=True)
    for n in WIDTHS:
        transpose([preview.filenames(i, revised=True) for i in ORDER[:n]], path(n))
        print(n, path(n).stat().st_size, flush=True)


def methods(n, group):
    if group in ("128000", "syntax") or n == 1:
        return OPS[4:]
    return OPS


def test():
    exe = build()
    subprocess.run(
        [
            "cargo",
            "clippy",
            "--offline",
            "--release",
            "--bin",
            "v2-benchmark",
            "--",
            "-D",
            "warnings",
        ],
        cwd=NATIVE,
        check=True,
    )
    return exe


def manifest(exe):
    return {
        "executable": digest(exe),
        "inputs": {
            group: {f.name: digest(f) for f in field.paths(group)}
            for group in sorted({g for _, g in JOBS})
        },
        "order": names(len(ORDER)),
        "columns": {str(n): digest(path(n)) for n in WIDTHS},
        "sources": {PROFILES[i][0]: preview.verify(i, revised=True) for i in ORDER},
    }


def runfile(n, group, j):
    return DIR / f"meter-{n}-{group}-{j}.json"


def expected(n, group, snapshot, field_tables):
    paths = field.paths(group)
    files = snapshot["inputs"][group]
    count = sum(len(json.loads(f.read_bytes())) for f in paths)
    # The verification handler compares every lane against its own scalar
    # counter. Check the exported first lane and rotated values against
    # independent, frozen scalar runs as well.
    ops = methods(n, group)
    size = n if "rotating_fast" in ops else 1
    rows = np.stack(
        [
            load(group, i, field_tables[PROFILES[i][0]], files, count)
            for i in ORDER[:size]
        ]
    )
    out = {}
    for mode in MODES:
        pred = rows[:, field.OPS.index("new_" + mode)]
        for prefix in ("serial", "one", "four"):
            out[prefix + "_" + mode] = pred[0]
        if size > 1:
            idx = np.arange(count)
            alt = pred[idx % n, idx]
            out["rotating_" + mode] = alt
            out["grouped_" + mode] = alt[np.argsort(idx % n, kind="stable")]
    assert set(out) == set(ops)
    return count, out


def count_check(n, group, snapshot, exe, tables):
    count, expected_values = expected(n, group, snapshot, tables)
    with worker(str(exe), field.paths(group), ",".join(names(n))) as (
        _,
        actual,
        command,
    ):
        assert actual == count and command("verify", 0)
        for k, pred in expected_values.items():
            np.testing.assert_array_equal(command(k, 0), pred)
    print(n, group, count, flush=True)
    return count


def measure(exe, snap, resume):
    read = meter()
    for j in range(PROCESSES):
        for n, group in JOBS[:: (-1 if j % 2 else 1)]:
            key = ",".join(names(n))
            dest = runfile(n, group, j)
            ops = methods(n, group)
            table = {
                "columns": snap["columns"][str(n)],
                "executable": snap["executable"],
            }
            if resume and dest.is_file():
                validate(
                    json.loads(dest.read_bytes()),
                    group,
                    key,
                    j,
                    snap["inputs"][group],
                    table,
                    ops,
                )
                continue
            row = observe(
                group, str(exe), j, read, ROUNDS, MILLIS, field.paths(group), ops, key
            )
            row["tables"] = table
            dest.write_text(json.dumps(row) + "\n")


def report_job(n, group, snap, tables):
    count, checks = expected(n, group, snap, tables)
    versions = {"columns": snap["columns"][str(n)], "executable": snap["executable"]}
    runs = []
    for j in range(PROCESSES):
        row = json.loads(runfile(n, group, j).read_bytes())
        validate(
            row,
            group,
            ",".join(names(n)),
            j,
            snap["inputs"][group],
            versions,
            methods(n, group),
        )
        for k, pred in checks.items():
            np.testing.assert_array_equal(row["counts"][k], pred)
        runs.append(row)
    data = {}
    for k in checks:
        stats = timing(runs, k, count, 1)
        # Each request yields either one count or N potentially different
        # counts. Do not invent a common reference token denominator.
        stats.pop("J_per_million_input_tokens")
        data[k] = stats
    return {"texts": count, "timings": data}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("test", "assemble", "validation", "measure", "report"),
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    DIR.mkdir(exist_ok=True)
    exe = NATIVE / "target/release/v2-benchmark"
    for task in args.tasks:
        if task == "test":
            exe = test()
        elif task == "assemble":
            assemble()
        else:
            tables = field.check_frozen()["parameters"]
            snap = manifest(exe)
            if task == "validation":
                for n, group in JOBS:
                    count_check(n, group, snap, exe, tables)
                export(SNAPSHOT, snap, args.check)
            else:
                assert snap == json.loads(SNAPSHOT.read_bytes())
                if task == "measure":
                    measure(exe, snap, args.resume)
                    assert snap == manifest(exe)
                else:
                    results = {
                        f"{n}/{g}": report_job(n, g, snap, tables) for n, g in JOBS
                    }
                    export(REPORT, {**snap, "results": results}, args.check)
