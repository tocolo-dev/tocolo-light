"""Exploratory runs only. Start a fresh worker and load a fresh copy per sweep."""

import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
from build import digest
from cache_lab import GROUPS, LAB, OUT, csv_out, json_out
from isolated import SingleGate
from probe import EXE, SPECS, call, job, panel


def race(folder, specs, sizes, cutoffs, groups, trials):
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    dest = LAB / "race" / folder
    rng = random.Random(70513)
    exe = digest(EXE)
    rows = []
    for g in groups:
        paths, texts = panel([("short", g)])
        options = [(spec, b, c) for spec in specs for b in sizes for c in cutoffs]
        times = defaultdict(list)
        for trial in range(trials):
            rng.shuffle(options)
            plan = [job(folder, spec, 0, b, c, True) for spec, b, c in options]
            fn = dest / f"{g}-{trial}.json"
            if not fn.exists():
                data = gate.run(
                    lambda plan=plan, paths=paths: {
                        "times": [a.tolist() for a in call(paths, plan)]
                    }
                )
                data.update(exe=exe, options=options)
                json_out(fn, data)
                print("accepted", g, trial, flush=True)
            data = json.loads(fn.read_bytes())
            assert exe == data["exe"] and data["options"] == list(map(list, options))
            for cfg, t in zip(options, data["times"], strict=True):
                times[cfg].append(t)
        for (spec, b, c), table in times.items():
            first, second, third = np.median(table, axis=0) / len(texts)
            rows.append(
                {
                    "group": g,
                    "spec": spec,
                    "bits": b,
                    "cutoff": c,
                    "first_ns": round(first, 2),
                    "second_ns": round(second, 2),
                    "third_ns": round(third, 2),
                }
            )
    csv_out("times.csv", rows, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("specs", nargs="*", default=SPECS)
    parser.add_argument("--bits", type=int, nargs="+", default=[16, 18])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[128])
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    race(args.folder, args.specs, args.bits, args.cutoffs, GROUPS, args.trials)
