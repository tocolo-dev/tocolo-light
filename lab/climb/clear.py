"""Repeat the final two warm methods after a longer build-free period.

Keep these single-process diagnostics separate from the original three
process medians. Do not select the more favorable run.
"""

import argparse
import csv
import json
import os

from accuracy import REPORT, write_csv
from build import OUT, digest
from isolated import SingleGate
from labels import PILOT
from measure import timed
from sensitivity import process
from short import EXE
from short_test import GROUPS, reference
from timings import check, trace

FOLDER = OUT / "clear"


def measure():
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    jobs = [(g, i, ["regular", "segmented"]) for i in PILOT for g in GROUPS]
    timed(gate, FOLDER, jobs, processes=1, executable=EXE, lookup=reference)
    report()


def report():
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    with (REPORT / "paired.csv").open() as f:
        initial = {
            (r["group"], r["model"]): r
            for r in csv.DictReader(f)
            if r["stage"] == "short" and r["method"] == "segmented"
        }
    diagnostics = []
    binary = digest(EXE)
    for file in sorted(FOLDER.glob("*.json")):
        row = json.loads(file.read_bytes())
        assert binary == row["binary"]
        data = process(file, history, times)
        assert data["clear_30s"] and data["index"] == 0
        first = initial.pop((row["group"], row["model"]))
        diagnostics.append(
            {
                **data,
                "original_speedup": first["speedup_over_regular"],
                "original_tenfold": int(float(first["speedup_over_regular"]) >= 10),
                "repeat_tenfold": int(data["regular_ns"] >= 10 * data["segmented_ns"]),
                **check(row, times, history),
                "binary": binary,
            }
        )
    assert len(diagnostics) == len(PILOT) * len(GROUPS) and not initial
    write_csv("clear.csv", diagnostics)
    print("Independent speed checks after 30 seconds without builds")
    for k in ("original_tenfold", "repeat_tenfold", "strict"):
        print(k, sum(d[k] for d in diagnostics), "of", len(diagnostics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("time", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"time": measure, "report": report}[parser.parse_args().op]()
