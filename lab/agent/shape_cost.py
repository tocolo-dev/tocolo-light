"""Paired first-pass costs on three fresh groups, two balanced cycles of four methods."""

import argparse
import os
from collections import defaultdict

import head_cost
import isolated_matrix as matrix
import numpy as np
import pair_check
import request
import shape_cases as cases
import shape_confirm as confirm
import shape_select as screen
from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter
from guard_report import guard
from isolated import SingleGate
from labels import EXACT
from quiet import trace
from residual_cases import pin
from traces import HERE

WORK = confirm.WORK / "cost"
META = WORK / "inputs.json"
PATHS = {p: WORK / (p + ".json") for p in cases.PANELS}


def binaries():
    return {
        screen.BASE: screen.EXE,
        "regular": request.EXE,
        screen.choice(): screen.EXE,
        "sampled": request.EXE,
    }


def answers(i):
    return WORK / f"answers-{i}.json"


def signature():
    return {
        "choice": digest(cases.CHOICE),
        "labels": digest(confirm.META),
        "script": digest(HERE / "shape_cost.py"),
        "matrix": digest(HERE / "isolated_matrix.py"),
        "workers": {k: digest(exe) for k, exe in binaries().items()},
        "gap": GAP_MS,
        "paths": {k: digest(p) for k, p in PATHS.items()},
        "answers": {str(i): digest(answers(i)) for i in PILOT},
    }


def prepare():
    head_cost.verify_counter()
    assert read(confirm.META) == confirm.signature()
    result = {i: {} for i in PILOT}
    for p, path in PATHS.items():
        rows = [read(confirm.path(p, f) / "text.json") for f in screen.FORMATS]
        pin(path, [rows[j % 2][j] for j in range(32)])
        scores = confirm.estimates(p)
        for i in PILOT:
            expected = {}
            ix = list(EXACT).index(i)
            for k, exe in binaries().items():
                x = [int(scores[k][j % 2, ix, j]) for j in range(32)]
                np.testing.assert_array_equal(pair_check.values(exe, [path], i, k), x)
                expected[k] = x
            result[i][p] = dict(expected, y=expected["regular"])
    for i, a in result.items():
        pin(answers(i), a)
    pin(META, signature())


def run(report):
    assert read(META) == signature()
    methods = binaries()
    expected = {i: read(answers(i)) for i in PILOT}
    log = OUT / (os.environ["MONITOR"] + ".jsonl")
    if not report:
        gate = SingleGate(log)
        clock = meter()
    records = defaultdict(list)
    for cycle in range(2):
        for _, job in matrix.plan(WORK, tuple(PATHS), tuple(methods)):
            g, i = job["group"], job["profile"]
            job["index"] += cycle * 4
            path = WORK / "runs" / f"{g}-{i}-{job['index']}.json"
            if not path.exists():
                assert not report
                item = gate.run(
                    lambda job=job: matrix.execute(job, PATHS, expected, methods, clock)
                )
                json_out(path, dict(job=job, **item))
                print("accepted", g, i, job["index"], flush=True)
            raw = read(path)
            assert (
                raw["job"] == job
                and list(raw["results"]) == job["order"]
                and raw["n"] == 32
            )
            records[g, i].append(raw)
    history = trace(log)
    stage = str((WORK / "runs").relative_to(LAB))
    csv_out(
        "guard.csv",
        [guard(history, [x[0] for x in history], stage, len(PATHS) * len(PILOT) * 8)],
        confirm.OUTPUT,
    )
    results = []
    for (g, i), sample in records.items():
        assert len(sample) == 8
        rows = [matrix.row(g, i, k, sample) for k in methods]
        y = np.array(expected[i][g]["y"])
        for row in rows:
            x = np.array(expected[i][g][row["method"]])
            row.update(
                wape=round(100 * abs(x - y).sum() / y.sum(), 6),
                outside5=int((20 * abs(x - y) > y).sum()),
            )
            for f in ("first_ns", "first_energy_nj", "pressure_ns", "reuse_ns"):
                row["base_" + f + "_ratio"] = round(row[f] / rows[0][f], 9)
            results.append(row)
    csv_out("times.csv", results, confirm.OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "measure", "report"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "prepare":
        prepare()
    else:
        run(args.op == "report")
