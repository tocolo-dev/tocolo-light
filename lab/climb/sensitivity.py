"""Recheck the newest comparison after longer build-free periods.

This is a post-hoc sensitivity check. It does not change trial selection or
the original benchmark. A stricter subset also requires at most 15% peak
background load for the entire preceding 30 seconds and the run itself.
Every paired observation comes from one process with shuffled method order.
"""

import csv
import itertools
import json
import os
import statistics
from bisect import bisect_right
from collections import defaultdict

import energy_report
from accuracy import REPORT, write_csv, write_json
from build import OUT
from measure import PROCESSES, ROUNDS
from quiet import GAP, PRE
from timings import EXPECTED, check, trace

SECONDS = 30


def preceding(history, times, start):
    lo = bisect_right(times, start - SECONDS) - 1
    hi = bisect_right(times, start)
    if lo < 0 or hi >= len(times):
        return {}
    rows = history[lo : hi + 1]
    if any(b[0] - a[0] > GAP for a, b in itertools.pairwise(rows)):
        return {}
    return {
        "build_free": int(all(not (r[3] or r[4]) for r in rows)),
        "max_background": max(max(0, r[2] - r[5]) for r in rows),
    }


def process(path, history, times):
    energy_report.ROUNDS = ROUNDS
    row = json.loads(path.read_bytes())
    audit = check(row, times, history)
    start = row["load"]["during"]["start"]
    before = preceding(history, times, start)
    clear = bool(before.get("build_free"))
    strict = clear and max(before["max_background"], audit["background_peak"]) <= PRE

    def stats(key):
        return energy_report.timing([row], key, row["n"], row["total"])

    full, light = stats("regular"), stats("segmented")
    return {
        "group": row["group"],
        "model": row["model"],
        "index": row["index"],
        "clear_30s": int(clear),
        "strict": int(strict),
        "pre_30s_peak_background": before.get("max_background"),
        "background_peak": audit["background_peak"],
        "background_mean": audit["background_mean"],
        "regular_ns": full["ns"],
        "segmented_ns": light["ns"],
        "speedup": round(full["ns"] / light["ns"], 4),
        "regular_uJ": full["uJ"],
        "segmented_uJ": light["uJ"],
    }


def main():
    if not __debug__:
        raise RuntimeError("Use checks")
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    assert all(b > a for a, b in itertools.pairwise(times))
    with (REPORT / "paired.csv").open() as f:
        measured = {
            (r["group"], r["model"]): r
            for r in csv.DictReader(f)
            if r["stage"] == "short" and r["method"] == "segmented"
        }
    assert len(measured) == EXPECTED["short"]
    groups = defaultdict(list)
    folder = OUT / "trials/short"
    records = [process(p, history, times) for p in sorted(folder.glob("*.json"))]
    for r in records:
        groups[r["group"], r["model"]].append(r)
    assert groups.keys() == measured.keys()
    results = []
    for key, rows in sorted(groups.items()):
        assert sorted(r["index"] for r in rows) == list(range(PROCESSES))
        original = measured[key]
        for subset in ("all", "clear_30s", "strict"):
            keep = [r for r in rows if subset == "all" or r[subset]]
            result = {
                "group": key[0],
                "model": key[1],
                "subset": subset,
                "trials": len(keep),
            }
            ratio = None
            if keep:
                for field in (
                    "regular_ns",
                    "segmented_ns",
                    "regular_uJ",
                    "segmented_uJ",
                ):
                    result[field] = statistics.median(r[field] for r in keep)
                ratio = result["regular_ns"] / result["segmented_ns"]
                result["speedup"] = round(ratio, 4)
                result["tenfold"] = int(ratio >= 10)
            if subset == "all":
                assert result["speedup"] == float(original["speedup_over_regular"])
                assert result["segmented_ns"] == float(original["ns"])
            results.append(result)
    write_csv("short_processes.csv", records)
    write_csv("short_sensitivity.csv", results)

    # Show what the observer detected outside the accepted measurements too.
    # Limit to the campaign span so that a replay yields identical numbers.
    paths = [*folder.glob("*.json"), *(OUT / "first_count").glob("*.json")]
    loads = [json.loads(p.read_bytes())["load"] for p in paths]
    lo = bisect_right(times, min(d["pre"]["start"] for d in loads)) - 1
    hi = bisect_right(times, max(d["during"]["end"] for d in loads))
    span = history[lo : hi + 1]
    observed = {
        "samples": len(span),
        "samples_with_builds_or_tests": sum(bool(r[3] or r[4]) for r in span),
        "samples_at_least_90pct_cpu_with_builds_or_tests": sum(
            bool(r[3] or r[4]) and r[2] >= 0.90 for r in span
        ),
        "peak_machine_cpu": max(r[2] for r in span),
        "peak_builders": max(r[3] for r in span),
        "peak_other_tests": max(r[4] for r in span),
    }
    write_json("short_campaign.json", observed)
    print(observed)
    for subset in ("all", "clear_30s", "strict"):
        scores = [r for r in results if r["subset"] == subset and r["trials"]]
        print(
            subset,
            sum(r["trials"] for r in scores),
            "processes,",
            len(scores),
            "matched comparisons,",
            sum(r["tenfold"] for r in scores),
            "at least tenfold",
        )


if __name__ == "__main__":
    main()
