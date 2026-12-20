"""Matched fresh sweeps for usage scenarios built on the seventh draw."""

import json
import os

from build import digest
from cache_lab import LAB, OUT, PILOT, csv_out, json_out
from first_pass import meter, once
from isolated import SingleGate
from report import time_summary
from stand_run import ROOT, STUDY, signature

# Give the host a break between independent processes, outside every
# measurement. Keep the worker pools and the measurements inside intact.
GAP_MS = 70


def sweeps(name, exe, methods, cases, prepare, measure):
    assert signature() == json.loads((ROOT / "manifest.json").read_bytes())
    binary, manifest = digest(exe), digest(ROOT / "manifest.json")
    if measure:
        read = meter()
        gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    folder = LAB / name
    trials = [[] for _ in cases]
    for t in range(len(methods)):
        for j in range(len(cases)):
            idx = (5 * t + j) % len(cases)
            case = cases[idx]
            i, g = case["profile"], case["group"]
            pos = (t + PILOT.index(i)) % len(methods)
            order = list(methods[pos:] + methods[:pos])
            path = folder / f"{idx}-{t}.json"
            job = dict(
                **case,
                order=order,
                index=t,
                binary=binary,
                manifest=manifest,
                gap_ms=GAP_MS,
            )
            if not path.exists():
                assert measure
                expected = prepare(**case)
                task = ([STUDY.path(g)], i, order, expected, read, exe)
                result = gate.run(lambda task=task: once(*task, gap_ms=GAP_MS))
                json_out(path, dict(job=job, **result))
                print("accepted", name, *case.values(), t, flush=True)
            row = json.loads(path.read_bytes())
            assert row["job"] == job and row["n"] == len(STUDY.answers(i, g)["y"])
            trials[idx].append(row["results"])
    rows = [
        dict(**case, method=k, rotations=len(data), **time_summary(data, k))
        for case, data in zip(cases, trials, strict=True)
        for k in methods
    ]
    csv_out(name + "_timing.csv", rows)
