"""Check the package builds with the same inputs and CPU meter as the policy study."""

import argparse
import json
import random
from functools import cache
from pathlib import Path

import energy
import numpy as np
import policy_benchmark as study
import policy_report
import small_benchmark as bench
from boundary_report import validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, put
from energy_report import timing
from panel_references import model
from small_package import ALL, METHODS, OUT, TRIO

METER = OUT / "meter"
GROUPS = (*study.GROUPS, "field", "syntax", "reading")
CONTROLS = ("bytes4", "chars4", *(METHODS[m][0] for m in ALL), "regular", "sampled")


def jobs():
    for g in GROUPS:
        yield g, "original", ()
        for modes in bench.SINGLES:
            yield g, "packed", modes
            yield g, "compact", modes
        if g in study.GROUPS:
            yield g, "packed", TRIO
            yield g, "packed", ALL


def label(layout, modes):
    return layout + ("-" + "+".join(modes) if modes else "")


@cache
def source(group, layout, modes):
    if layout == "original":
        exe = study.EXE
        ops = CONTROLS
        files = study.paths(group)
        route = "exact:" + model(0)
        stamp = bench.frozen()["executable"]
    else:
        dest = bench.locations("o200k", modes, layout)
        row = json.loads((dest / "size.json").read_bytes())
        assert row["sources"] == bench.sources()
        exe = dest / "check"
        ops = modes
        files = [bench.inputs(group)[0]]
        route = "time:" + model(0)
        stamp = row["client"]
    assert digest(exe) == stamp
    return exe, ops, files, route, stamp


def runfile(job, index):
    g, layout, modes = job
    return METER / g / f"{label(layout, modes)}-{index}.json"


def load(job, index):
    proc = json.loads(runfile(job, index).read_bytes())
    exe, ops, files, route, stamp = source(*job)
    inputs = {p.name: digest(p) for p in files}
    validate(
        proc, job[0], route, index, inputs, bench.frozen()["parameters"]["o200k"], ops
    )
    assert proc["executable"] == stamp and Path(proc["key"]).name == exe.name
    return proc


def record(resume):
    bench.frozen()
    read = energy.meter()
    tasks = list(jobs())
    for job in tasks:
        source(*job)
    for index in range(PROCESSES):
        random.Random(83457 + index).shuffle(tasks)
        for job in tasks:
            dest = runfile(job, index)
            if resume and dest.exists():
                load(job, index)
                continue
            exe, ops, files, route, stamp = source(*job)
            data = energy.observe(
                job[0], str(exe), index, read, ROUNDS, MILLIS, files, ops, route
            )
            data.update(tables=bench.frozen()["parameters"]["o200k"], executable=stamp)
            put(dest, json.dumps(data).encode())


@cache
def answers(group):
    f = bench.frozen()
    return policy_report.reference(
        group, 0, f["parameters"]["o200k"], f["inputs"][group]
    )


def summarize():
    results = {}
    idle = []
    for job in jobs():
        group, layout, modes = job
        runs = [load(job, index) for index in range(PROCESSES)]
        observed = runs[0]["counts"]
        assert all(r["counts"] == observed for r in runs)
        idle.extend(r["idle_50ms_nj"] for r in runs)
        actual, earlier = answers(group)
        methods = {}
        for op, counts in observed.items():
            name = METHODS[op][0] if op in METHODS else op
            if op != "sampled":
                np.testing.assert_array_equal(
                    actual if op == "regular" else earlier[name], counts
                )
            result = timing(runs, op, len(actual), int(actual.sum()))
            result["wape"] = round(
                float(100 * np.abs(actual - counts).sum() / actual.sum()), 5
            )
            methods[op] = result
        results.setdefault(group, {})[label(layout, modes)] = methods
    return {
        "family": "o200k",
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
        "batches": sum(len(source(*job)[1]) for job in jobs()) * PROCESSES * ROUNDS,
        "idle_max_nj": max(idle),
        "source": digest(Path(__file__)),
        "results": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    record(args.resume)
    put(METER / "summary.json", json.dumps(summarize(), indent=2).encode())
