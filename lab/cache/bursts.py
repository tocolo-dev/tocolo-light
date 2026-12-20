"""Time individual calls and small batches on a fixed prefix of the shuffled draw.

The clock is read once per batch. Data used for intervening memory pressure is
outside the timer. These are latency diagnostics, not a direct energy test.
"""

import argparse
import json
import os
from collections import defaultdict

import energy
import numpy as np
from build import digest
from cache_lab import LAB, OUT, PILOT, csv_out, json_out
from compare import EXE
from evaluate import reference, verify
from fresh import input_file
from isolated import SingleGate
from labels import model

DEST = LAB / "bursts"
GROUPS = ("clinc", "mixed")
WIDTHS = (1, 8, 64)
MIB = (0, 8, 32)
N = 192
OPS = ("regular", "compact", "segmented", "bytes4")
RUNS = 4


def files(g):
    page = json.loads(input_file(g).read_bytes())
    assert len(page) >= N
    file = DEST / f"inputs/{g}.json"
    json_out(file, page[:N])
    return [file]


def once(paths, answers, i, order, schedule):
    result = {}
    for k in order:
        with energy.worker(str(EXE), paths, k + ":" + model(i)) as (_, n, cmd):
            assert n == N
            result[k] = {}
            for width, mib in schedule:
                values = cmd("burst", (width << 8) | mib)
                assert len(values) * width == n and min(values) >= 0
                result[k][f"{width}-{mib}"] = values
            np.testing.assert_array_equal(cmd(k, 0), answers[k][:N])
    return {"times": result}


def measure():
    verify()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    binary = digest(EXE)
    schedule = [(width, mib) for width in WIDTHS for mib in MIB]
    # Report steady single-call costs and cold re-entry. Rotate method and
    # schedule order. None of these calls are the primary first-pass timer.
    for r in range(RUNS):
        for i in PILOT[r:] + PILOT[:r]:
            for g in GROUPS:
                order = list(OPS[r:] + OPS[:r])
                at = (r * 2 + PILOT.index(i)) % len(schedule)
                pairs = schedule[at:] + schedule[:at]
                paths = files(g)
                job = {
                    "profile": i,
                    "group": g,
                    "binary": binary,
                    "index": r,
                    "input": digest(paths[0]),
                    "order": order,
                    "sequence": list(map(list, pairs)),
                }
                path = DEST / f"{i}-{g}-{r}.json"
                if path.exists():
                    assert json.loads(path.read_bytes())["job"] == job
                    continue
                answers = reference(False, g, i)
                data = gate.run(
                    lambda paths=paths, answers=answers, i=i, order=order, pairs=pairs: (
                        once(paths, answers, i, order, pairs)
                    )
                )
                json_out(path, dict(job=job, **data))
                print("accepted", i, g, r, flush=True)


def report():
    values = defaultdict(list)
    for path in sorted(DEST.glob("*.json")):
        row = json.loads(path.read_bytes())
        job = row["job"]
        i, g = job["profile"], job["group"]
        assert digest(EXE) == job["binary"] and digest(files(g)[0]) == job["input"]
        for k in OPS:
            for width in WIDTHS:
                for mib in MIB:
                    v = row["times"][k][f"{width}-{mib}"]
                    assert len(v) * width == N
                    values[i, g, k, width, mib].append(np.array(v) / width)
    result = []
    for (i, g, k, width, mib), block in sorted(values.items()):
        assert len(block) == RUNS
        # Each block contains the same inputs in the same order. Avoid
        # treating replays as additional independent examples.
        median = np.median(block, axis=0)
        result.append(
            {
                "profile": i,
                "group": g,
                "method": k,
                "width": width,
                "mib": mib,
                "batches": len(median),
                "mean_ns": round(float(median.mean()), 3),
                "p50_ns": round(float(np.median(median)), 3),
                "p95_ns": round(float(np.quantile(median, 0.95, method="higher")), 3),
            }
        )
    assert len(result) == len(PILOT) * len(GROUPS) * len(OPS) * len(WIDTHS) * len(MIB)
    csv_out("bursts.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("measure", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "measure":
        measure()
    report()
