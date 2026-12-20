"""Time first use and immediate reuse without individual-call clock overhead.

The same compiled worker and counter setup as the short study serve three
whole-corpus sweeps per method. No count or verification prewarms a counter.
Rotate which method sees the data first in each of three processes.
"""

import argparse
import json
import os
from collections import defaultdict
from functools import partial
from statistics import median

import energy
import numpy as np
from accuracy import write_csv
from build import OUT, digest, put
from isolated import SingleGate
from labels import PILOT, inputs, model
from quiet import trace
from sensitivity import preceding
from short import EXE
from short_test import GROUPS, reference
from timings import check

FOLDER = OUT / "passes"
METHODS = ("regular", "segmented", "sel")
REPEATS = 3


def once(job, paths, truth):
    with energy.worker(str(EXE), paths, job["model"]) as (_, n, call):
        assert n == len(truth["y"])
        times = {k: [call(k, 1) / n for _ in range(REPEATS)] for k in job["order"]}
        for k in job["order"]:
            np.testing.assert_array_equal(call(k, 0), truth[k])
    return {"job": job, "n": n, "times": times}


def measure():
    FOLDER.mkdir(exist_ok=True)
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    binary = digest(EXE)
    jobs = [(g, i) for i in PILOT for g in GROUPS]
    for index in range(len(METHODS)):
        for group, i in jobs[5 * index :] + jobs[: 5 * index]:
            paths = inputs(group)
            job = {
                "group": group,
                "model": model(i),
                "index": index,
                "input": digest(paths[0]),
                "binary": binary,
                "order": list(METHODS[index:] + METHODS[:index]),
            }
            file = FOLDER / f"{group}-{i}-{index}.json"
            if file.exists():
                assert json.loads(file.read_bytes())["job"] == job
                continue
            result = gate.run(partial(once, job, paths, reference(group, i)))
            put(file, json.dumps(result).encode())
            print("accepted", group, i, index, flush=True)
    report()


def report():
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    binary = digest(EXE)
    groups = defaultdict(list)
    observations = []
    for file in sorted(FOLDER.glob("*.json")):
        row = json.loads(file.read_bytes())
        j = row["job"]
        g, name, idx = j["group"], j["model"], j["index"]
        assert j["input"] == digest(inputs(g)[0]) and j["binary"] == binary
        assert j["order"] == list(METHODS[idx:] + METHODS[:idx])
        assert preceding(history, times, row["load"]["during"]["start"])["build_free"]
        observations.append(
            {
                "group": g,
                "model": name,
                "index": idx,
                "clear_30s": 1,
                **check(row, times, history),
                "binary": binary,
            }
        )
        groups[g, name].append(row)
    assert set(groups) == {(g, model(i)) for i in PILOT for g in GROUPS}
    summary = []
    for (g, name), rows in sorted(groups.items()):
        assert sorted(r["job"]["index"] for r in rows) == list(range(len(METHODS)))
        assert all(r["n"] == rows[0]["n"] for r in rows)
        for k in METHODS:
            costs = [r["times"][k] for r in rows]
            assert all(len(t) == REPEATS and min(t) > 0 for t in costs)
            a, b, c = [round(median(col), 4) for col in zip(*costs, strict=True)]
            summary.append(
                {
                    "group": g,
                    "model": name,
                    "n": rows[0]["n"],
                    "method": k,
                    "first_ns": a,
                    "second_ns": b,
                    "third_ns": c,
                    "fastest_first_ns": round(min(t[0] for t in costs), 4),
                    "slowest_first_ns": round(max(t[0] for t in costs), 4),
                }
            )
    write_csv("passes.csv", summary)
    write_csv("passes_monitor.csv", observations)
    print("Verified", len(observations), "independent processes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("time", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"time": measure, "report": report}[parser.parse_args().op]()
