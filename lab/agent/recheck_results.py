"""Recompute order-adjusted ratios and individual latency summaries from raw trials."""

import os
from collections import defaultdict
from math import sqrt
from statistics import median

import numpy as np
import recheck as run
import staging
from adapt_inputs import read
from build import OUT
from cache_lab import LAB, PILOT, csv_out
from guard_report import guard
from quiet import trace
from recheck import BASE, GROUPS, METHODS, NATURAL, OUTPUT, PHASES

CLASSES = {
    "unsampled": ("size256", "size4096"),
    "close": ("size16384", "k48", "k56", "size65536"),
    "wide": ("k72", "k88", "k104", "k224", "k288"),
    "coding": ("coding",),
    "search": ("search", "literal"),
}


def collect(phase):
    grouped = defaultdict(list)
    for path, job in run.plan(phase):
        trial = read(path)
        assert job == trial["job"]
        assert list(trial["results"]) == job["order"]
        assert trial["n"] == len(read(run.expected(job["profile"]))[job["group"]])
        for z in trial["results"].values():
            if phase == "first":
                assert z["first"]["reps"] == z["pressure"]["reps"] == 1
                assert z["reuse"]["reps"] > 1
            else:
                assert len(z) == trial["n"] and min(z) > 0
        grouped[job["group"], job["profile"]].append(trial)
    return grouped


def costs(trials, field, stage):
    data = {}
    for order in ("both", *METHODS):
        sample = [t for t in trials if order == "both" or t["job"]["order"][0] == order]
        assert len(sample) == (len(trials) if order == "both" else len(trials) // 2)
        for method in METHODS:
            data[method + "_" + order] = median(
                t["results"][method][stage][field] for t in sample
            )
    data["pooled"] = data["after_both"] / data["before_both"]
    data["ratio"] = sqrt(
        data["after_before"]
        / data["before_before"]
        * data["after_after"]
        / data["before_after"]
    )
    return {k: round(v, 9) for k, v in data.items()}


def detailed(grouped):
    result = []
    for (g, i), trials in grouped.items():
        assert len(trials) == PHASES["first"]
        quiet = [r for r in trials if r["load"]["during"]["background_peak"] <= 0.10]
        for stage in ("first", "pressure", "reuse"):
            for field in ("ns", "energy_nj", "cycles", "instructions", "cpu_ns"):
                row = {
                    "group": g,
                    "profile": i,
                    "phase": stage,
                    "metric": field,
                    "n": trials[0]["n"],
                    "rounds": len(trials),
                    "quiet": len(quiet),
                }
                row.update(costs(trials, field, stage))
                row["quiet_pooled"] = ""
                if len(quiet) >= 3:
                    a, b = [
                        median(t["results"][m][stage][field] for t in quiet)
                        for m in METHODS
                    ]
                    row["quiet_pooled"] = round(b / a, 9)
                result.append(row)
    return result


def summary(rows):
    assert set(GROUPS) == {g for members in CLASSES.values() for g in members}
    passing = True
    results = []
    for name, members in CLASSES.items():
        subset = [r for r in rows if r["group"] in members]
        record = {"class": name, "pairs": len(members) * len(PILOT)}
        for phase in ("first", "pressure", "reuse"):
            for field in ("ns", "energy_nj", "cycles", "instructions"):
                v = [r for r in subset if (r["phase"], r["metric"]) == (phase, field)]
                assert len(v) == record["pairs"]
                record[f"{phase}_{field}"] = round(median(r["ratio"] for r in v), 8)
                if phase == "first":
                    record[f"pooled_{field}"] = round(median(r["pooled"] for r in v), 8)
                    if field == "ns":
                        quiet = [
                            r["quiet_pooled"] for r in v if r["quiet_pooled"] != ""
                        ]
                        record.update(
                            wins=sum(r["ratio"] < 1 for r in v),
                            quiet=len(quiet),
                            quiet_ns=round(median(quiet), 8) if quiet else "",
                        )
        t = record["first_ns"]
        ok = (
            (t <= 0.85 and 4 * record["wins"] >= 3 * record["pairs"])
            if name in ("search", "wide")
            else t <= 1.05
        )
        passing &= ok
        record.update(
            pass_latency=int(ok), energy_flag=int(record["first_energy_nj"] > 1.1)
        )
        results.append(record)
        print(
            name,
            record["wins"],
            "of",
            record["pairs"],
            "time",
            t,
            "energy",
            record["first_energy_nj"],
            "quiet",
            record["quiet_ns"],
        )
    print("latency test", "pass" if passing else "fail")
    return results


def singles(phase):
    data = collect(phase)
    assert len(data) == len(PILOT) * len(NATURAL)
    rows = []
    for (g, i), trials in data.items():
        assert len(trials) == PHASES[phase]
        row = {
            "group": g,
            "profile": i,
            "mib": 32 if phase == "pressure" else 0,
            "n": trials[0]["n"],
            "rounds": len(trials),
        }
        a, b = [
            np.array([t["results"][m] for t in trials], dtype="i8") for m in METHODS
        ]
        assert a.shape == b.shape == (row["rounds"], row["n"])
        for q in [50, 95]:
            for m, v in zip(METHODS, (a, b), strict=True):
                row[f"{m}_p{q}_ns"] = int(np.percentile(v, q, method="higher"))
            row[f"ratio_p{q}"] = round(
                row[f"after_p{q}_ns"] / row[f"before_p{q}_ns"], 8
            )
        row["wins"] = int((np.median(b, axis=0) < np.median(a, axis=0)).sum())
        rows.append(row)
    return rows


def report():
    assert read(run.META) == run.signature()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    gates = [
        guard(
            history,
            times,
            str((BASE / k).relative_to(LAB)),
            n * len(PILOT) * (len(GROUPS) if k == "first" else len(NATURAL)),
        )
        for k, n in PHASES.items()
    ]
    csv_out("guard.csv", gates, OUTPUT)
    first = collect("first")
    rows = detailed(first)
    csv_out("cost.csv", rows, OUTPUT)
    csv_out("summary.csv", summary(rows), OUTPUT)
    csv_out("individual.csv", singles("idle") + singles("pressure"), OUTPUT)
    csv_out(
        "times.csv",
        [staging.summary(g, i, t, t[0]["n"]) for (g, i), t in first.items()],
        OUTPUT,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    report()
