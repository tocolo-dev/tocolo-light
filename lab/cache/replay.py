"""Same byte values, same order, same binary. Change only the addresses."""

import json
import os
import subprocess
from collections import defaultdict
from statistics import median

from build import digest
from cache_lab import GROUPS, HERE, LAB, OUT, csv_out, json_out
from footprint import FOLDER
from isolated import SingleGate

BINARY = LAB / "replay"
DEST = LAB / "layout"
WEIGHTS = OUT / "packs/o200k.tlw"


def run(g):
    path = FOLDER / f"{g}-0.bin"
    raw = subprocess.check_output([BINARY, WEIGHTS, path]).decode().splitlines()
    return {"binary": digest(BINARY), "group": g, "trace": digest(path), "rows": raw}


def measure():
    subprocess.run(
        ["rustc", "--edition", "2024", "-O", HERE / "replay.rs", "-o", BINARY],
        check=True,
    )
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    summary, checks = [], []
    for g in GROUPS:
        path = DEST / (g + ".json")
        if not path.exists():
            row = gate.run(lambda g=g: run(g))
            json_out(path, row)
            print("accepted", g, flush=True)
        row = json.loads(path.read_bytes())
        assert row["binary"] == digest(BINARY) and row["group"] == g
        assert row["trace"] == digest(FOLDER / f"{g}-0.bin")
        results = defaultdict(list)
        for line in row["rows"]:
            _, layout, repeat, n, ns = line.split(",")
            results[layout, int(repeat)].append(int(ns) / int(n))
        for (layout, r), data in sorted(results.items()):
            assert len(data) == 14
            summary.append(
                {
                    "group": g,
                    "layout": layout,
                    "sweep": r,
                    "trials": len(data),
                    "ns_per_byte_read": round(median(data), 5),
                    "relative_to_native": round(
                        median(data) / median(results["native", r]), 5
                    ),
                }
            )
        checks.append({"group": g, **row["load"]})
    csv_out("layout.csv", summary)
    json_out(LAB / "layout_load.json", checks)


if __name__ == "__main__":
    measure()
