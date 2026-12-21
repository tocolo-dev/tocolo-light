"""Confirm medium latency in two cycles of position-balanced four-way launches."""

import argparse
import os
from collections import defaultdict

import head_cost
import isolated_matrix
import medium_cases as cases
import medium_confirm as confirm
import medium_time as speed
import numpy as np
import pair_check
import request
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
OUTPUT = confirm.REPORT
META = WORK / "inputs.json"


def binaries():
    new = confirm.choice()
    assert new != "chosen"
    return {
        "before": speed.EXE,
        "regular": request.EXE,
        "chosen": speed.EXE,
        new: speed.EXE,
    }


def file(name):
    return WORK / f"{name}.json"


def groups():
    for p, n in cases.PANELS.items():
        s, sizes = confirm.estimates(p)
        valid = [j for j in range(n) if confirm.medium(sizes[j % 2, j])]
        if len(valid) >= 32:
            yield p, p, valid[:32], s
        else:
            print(p, "only", len(valid), "qualifying medium histories", flush=True)
        if p == "pages":
            yield "search", p, list(range(32)), s


def signature(names):
    return {
        "plan": digest(cases.PLAN),
        "choice": digest(cases.CHOICE),
        "inputs": digest(confirm.META),
        "settings": digest(speed.META),
        "script": digest(HERE / "medium_cost.py"),
        "matrix": digest(HERE / "isolated_matrix.py"),
        "worker": {k: digest(x) for k, x in binaries().items()},
        "gap": GAP_MS,
        "paths": {p: digest(file(p)) for p in names},
        "truth": {str(i): digest(file(i)) for i in PILOT},
    }


def prepare():
    head_cost.verify_counter()
    assert read(confirm.META) == confirm.signature()
    assert read(speed.META) == speed.signature()
    answers = {i: {} for i in PILOT}
    names = []
    for name, p, ix, scores in groups():
        names.append(name)
        inputs = [read(confirm.path(p, f) / "text.json") for f in cases.base.FORMATS]
        pin(file(name), [inputs[j % 2][j] for j in ix])
        for i in PILOT:
            expected = {}
            for k, exe in binaries().items():
                y = scores["new" if k == confirm.choice() else k]
                values = [int(y[j % 2, list(EXACT).index(i), j]) for j in ix]
                np.testing.assert_array_equal(
                    pair_check.values(exe, [file(name)], i, k), values
                )
                expected[k] = values
            answers[i][name] = dict(expected, y=expected["regular"])
    for i, v in answers.items():
        pin(file(i), v)
    pin(META, signature(names))


def run(report):
    names = list(read(META)["paths"])
    assert read(META) == signature(names)
    monitor = OUT / (os.environ["MONITOR"] + ".jsonl")
    if not report:
        gate = SingleGate(monitor)
        clock = meter()
    answers = {i: read(file(i)) for i in PILOT}
    paths = {g: file(g) for g in names}
    methods = binaries()
    records = defaultdict(list)
    for rotation in range(2):
        for _, job in isolated_matrix.plan(WORK, names, tuple(methods)):
            j = job["index"] + rotation * 4
            g, i = job["group"], job["profile"]
            job["index"] = j
            path = WORK / "runs" / f"{g}-{i}-{j}.json"
            if not path.exists():
                assert not report
                values = gate.run(
                    lambda job=job: isolated_matrix.execute(
                        job, paths, answers, methods, clock
                    )
                )
                json_out(path, dict(job=job, **values))
                print("accepted", g, i, j, flush=True)
            data = read(path)
            assert (
                data["job"] == job
                and list(data["results"]) == job["order"]
                and data["n"] == 32
            )
            records[g, i].append(data)
    h = trace(monitor)
    stage = str((WORK / "runs").relative_to(LAB))
    csv_out(
        "guard.csv",
        [guard(h, [x[0] for x in h], stage, len(names) * len(PILOT) * 8)],
        OUTPUT,
    )
    rows = []
    for (g, i), runs in records.items():
        assert len(runs) == 8
        y = np.array(answers[i][g]["y"])
        for k in methods:
            v = isolated_matrix.row(g, i, k, runs)
            x = np.array(answers[i][g][k])
            v.update(
                method="new" if k == confirm.choice() else k,
                wape=round(100 * abs(x - y).sum() / y.sum(), 6),
                outside5=int((20 * abs(x - y) > y).sum()),
            )
            rows.append(v)
    csv_out("times.csv", rows, OUTPUT)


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
