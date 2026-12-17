"""Interleave each shared fingerprint with the multi-family correction it selects."""

import argparse
import json
import subprocess

import columns_benchmark as previous
import field_benchmark as field
import numpy as np
from boundary_labels import OUT
from boundary_report import export, validate
from columns_benchmark import names
from energy import (
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
    worker,
)
from energy_report import timing
from profiles import ROOT
from v2_benchmark import native

DIR = OUT / "rows"
NATIVE = OUT / "rows-native"
EXE = NATIVE / "target/release/v2-benchmark"
SNAPSHOT = DIR / "validation.json"
REPORT = ROOT / "docs/rows.json"
JOBS = (
    *((n, "transfer") for n in (4, 8, 16, 19)),
    *((n, g) for n in (4, 19) for g in ("field", "128000")),
)
OPS = (
    "separate",
    "adjacent",
    "four",
    "short",
    "padded",
    "padded_short",
    "copies",
    "copies_short",
)


def build():
    light = private_crate(NATIVE, modules=("columns", "rows"))
    src = light / "src/v2"
    original = (src / "columns.rs").read_text()
    marker = "    // Score the first and remaining end pairs"
    assert original.count(marker) == 1
    # Reuse the original edge handling, run detection, sampling and final
    # integer scaling exactly. Only change the layout and reduction loop.
    tail = original[original.index(marker) :]
    new = (src / "rows.rs").read_text()
    split = "    // The assembly script places"
    assert new.count(split) == 1
    put(src / "rows.rs", (new.split(split)[0] + tail).encode())
    assert EXE == native(
        False, folder=NATIVE, light=light, source="rows_bench.rs", reference=False
    )
    for flags in (["--bin", "v2-benchmark"], ["-p", "tocolo-light", "--lib"]):
        subprocess.run(
            [
                "cargo",
                "clippy",
                "--offline",
                "--release",
                *flags,
                "--",
                "-D",
                "warnings",
            ],
            check=True,
            cwd=NATIVE,
        )


def snapshot():
    src = previous.manifest(previous.NATIVE / "target/release/v2-benchmark")
    assert src == json.loads(previous.SNAPSHOT.read_bytes())
    return {
        "original": digest(previous.SNAPSHOT),
        "executable": digest(EXE),
        "sources": {
            k: digest(ROOT / "lab" / k)
            for k in (
                "columns.rs",
                "rows.rs",
                "rows_bench.rs",
                "rows_benchmark.py",
                "metered.rs",
            )
        },
        "order": src["order"],
        "columns": src["columns"],
        "inputs": src["inputs"],
    }


def expected(n, g, snap, tables):
    count, rows = previous.expected(n, g, snap, tables)
    return count, rows["serial_balanced"]


def test(snap, tables):
    for n, g in JOBS:
        size, values = expected(n, g, snap, tables)
        with worker(str(EXE), field.paths(g), ",".join(names(n))) as (
            _,
            count,
            command,
        ):
            assert count == size and command("verify", 0)
            for name in OPS:
                np.testing.assert_array_equal(values, command(name, 0))
        print(g, n, size, flush=True)


def runfile(n, g, index):
    return DIR / f"meter-{g}-{n}-{index}.json"


def runs(snap, resume):
    read = meter()
    for j in range(PROCESSES):
        for n, g in JOBS[:: (-1 if j % 2 else 1)]:
            path = runfile(n, g, j)
            key = ",".join(names(n))
            if resume and path.exists():
                validate(
                    json.loads(path.read_bytes()),
                    g,
                    key,
                    j,
                    snap["inputs"][g],
                    snap,
                    OPS,
                )
                continue
            row = observe(
                g, str(EXE), j, read, ROUNDS, MILLIS, field.paths(g), OPS, key
            )
            row["tables"] = snap
            put(path, json.dumps(row).encode())
    assert snapshot() == snap


def report(snap, tables):
    result = {}
    for n, g in JOBS:
        count, values = expected(n, g, snap, tables)
        data = []
        for j in range(PROCESSES):
            row = json.loads(runfile(n, g, j).read_bytes())
            validate(row, g, ",".join(names(n)), j, snap["inputs"][g], snap, OPS)
            for name in OPS:
                np.testing.assert_array_equal(values, row["counts"][name])
            data.append(row)
        scores = {}
        for k in OPS:
            item = timing(data, k, count, 1)
            item.pop("J_per_million_input_tokens")
            scores[k] = item
        result[f"{n}/{g}"] = {"texts": count, "timings": scores}
    return {**snap, "results": result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("build", "test", "measure", "report"))
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "build":
            build()
            continue
        tables = field.check_frozen()["parameters"]
        info = snapshot()
        if task == "test":
            test(info, tables)
            export(SNAPSHOT, info, args.check)
        else:
            assert info == json.loads(SNAPSHOT.read_bytes())
            if task == "measure":
                runs(info, args.resume)
            else:
                export(REPORT, report(info, tables), args.check)
