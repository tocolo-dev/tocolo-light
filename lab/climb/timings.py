"""Summarize only completed, load-checked, paired trials. Preserve process medians."""

import argparse
import itertools
import json
import os
import statistics
from bisect import bisect_right
from collections import defaultdict

import energy_report
from accuracy import write_csv, write_json
from build import OUT, PIN, verify_export
from measure import PROCESSES, ROUNDS
from quiet import GAP, LEAD, LIMIT, PRE

STAGES = (
    "profiles",
    "curve",
    "compare",
    "serial",
    "sealed",
    "applications",
    "sites",
    "alternatives",
    "corpus",
    "replication",
    "controls",
    "short",
    "contexts",
)
EXPECTED = {
    "profiles": 12,
    "curve": 9,
    "compare": 3,
    "serial": 4,
    "sealed": 4,
    "applications": 11,
    "sites": 6,
    "default": 4,
    "one": 1,
    "four": 1,
    "alternatives": 7,
    "corpus": 3,
    "replication": 16,
    "controls": 3,
    "short": 16,
    "contexts": 4,
}


def trace(path):
    return [
        json.loads(line)
        for line in path.read_bytes().splitlines(keepends=True)
        if line.endswith(b"\n")
    ]


def check(row, times, history):
    for name in ("pre", "during"):
        measured = row["load"][name]
        lo = bisect_right(times, measured["start"]) - 1
        hi = lo + measured["samples"]
        assert 0 <= lo < hi <= len(history)
        assert times[lo] <= measured["start"] <= measured["end"] <= times[hi - 1]
        assert all(
            b - a <= GAP
            for a, b in zip(times[lo : hi - 1], times[lo + 1 : hi], strict=True)
        )
        if name == "pre":
            assert measured["end"] - measured["start"] >= LEAD - 0.001
        samples = history[lo:hi]
        assert not any(b or t for _, _, _, b, t, _ in samples)
        limits = [max(0, r[2] - r[5]) if name == "during" else r[2] for r in samples]
        assert max(limits) == measured["background_peak"] and max(limits) <= (
            PRE if name == "pre" else LIMIT
        )
        assert max(r[2] for r in samples) == measured["peak"]
    return {
        "pre_peak": row["load"]["pre"]["peak"],
        "background_peak": row["load"]["during"]["background_peak"],
        "host_peak": row["load"]["during"]["peak"],
        "background_mean": round(statistics.mean(limits), 5),
        "host_mean": round(row["load"]["during"]["mean"], 5),
        "logical_cpus": row["load"]["during"]["logical"],
        "samples": len(samples),
        "max_gap_s": round(max(b[0] - a[0] for a, b in itertools.pairwise(samples)), 5),
        "builders_peak": max(t[3] for t in samples),
        "other_tests_peak": max(t[4] for t in samples),
        "discarded": row["load"]["discarded"],
        "monitored_s": round(
            row["load"]["during"]["end"] - row["load"]["during"]["start"], 4
        ),
    }


def table(folder, stage, history, times, strict=True):
    groups = defaultdict(list)
    guards = []
    for file in sorted(folder.glob("*.json")):
        t = json.loads(file.read_bytes())
        assert t["rounds"] == ROUNDS and t["reference"] == PIN
        k = (t["group"], t["model"])
        groups[k].append(t)
        guards.append(
            {
                "stage": stage,
                "group": k[0],
                "model": k[1],
                "index": t["index"],
                **check(t, times, history),
                "binary": t["binary"],
            }
        )
    if strict:
        assert len(groups) == EXPECTED[stage], (stage, len(groups))
    results = []
    for (name, model), rows in sorted(groups.items()):
        if len(rows) != PROCESSES and not strict:
            continue
        rows.sort(key=lambda t: t["index"])
        assert [r["index"] for r in rows] == list(range(PROCESSES))
        first = rows[0]
        for k in ("n", "total", "files", "methods", "binary", "millis", "fp", "fn"):
            assert all(r.get(k) == first.get(k) for r in rows)
        for k in first["methods"]:
            t = energy_report.timing(rows, k, first["n"], first["total"])
            results.append(
                {
                    "stage": stage,
                    "group": name,
                    "model": model,
                    "method": k,
                    "n": first["n"],
                    "wall_ns": t["ns"],
                    "estimated_uJ": t["uJ"],
                    "cpu_ns": t["cpu_ns"],
                    "cores": t["cores"],
                    "instructions": t["instructions"],
                    "cycles": t["cycles"],
                    "fastest_process_ns": min(t["process_ns"]),
                    "slowest_process_ns": max(t["process_ns"]),
                    "min_uJ": min(t["process_uJ"]),
                    "max_uJ": max(t["process_uJ"]),
                    "false_accept": first.get("fp", {}).get(k),
                    "false_reject": first.get("fn", {}).get(k),
                }
            )
    return results, guards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true", help="Include the third sample")
    parser.add_argument("--contexts", action="store_true", help="Include long contexts")
    parser.add_argument("--partial", action="store_true", help="Display progress only")
    parser.add_argument(
        "--controls", action="store_true", help="Include aggregate controls"
    )
    parser.add_argument(
        "--replication",
        action="store_true",
        help="Include the sealed independent repeat",
    )
    parser.add_argument(
        "--followups", action="store_true", help="Require both post-hoc comparisons"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use checks")
    verify_export()
    energy_report.ROUNDS = ROUNDS
    history = trace(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    times = [r[0] for r in history]
    assert all(b > a for a, b in itertools.pairwise(times))
    records = []
    logs = []
    for stage in EXPECTED:
        if stage == "contexts" and not args.contexts:
            continue
        if stage == "short" and not args.short:
            continue
        if stage == "controls" and not args.controls:
            continue
        if stage == "replication" and not args.replication:
            continue
        if stage in ("alternatives", "corpus") and not args.followups:
            continue
        folder = OUT / ("trials" if stage in STAGES else "batch") / stage
        rs, gs = table(folder, stage, history, times, not args.partial)
        records.extend(rs)
        logs.extend(gs)
        print(stage, len(gs), len(rs))
    cold = []
    launches = sorted((OUT / "activation").glob("*.json"))
    if args.short:
        launches.extend(sorted((OUT / "first_count").glob("*.json")))
    for p in launches:
        d = json.loads(p.read_bytes())
        stage = "startup" if p.parent.name == "activation" else "first_count"
        logs.append(
            {
                "stage": stage,
                "group": stage,
                "model": d["model"],
                "index": 0,
                **check(d, times, history),
                "binary": d["binary"],
            }
        )
        for k, samples in d["samples"].items():
            assert len(samples) == 9
            cold.append(
                {
                    "model": d["model"],
                    "method": k,
                    "trials": len(samples),
                    "median_ns": statistics.median(samples),
                    "min_ns": min(samples),
                    "max_ns": max(samples),
                }
            )
    info = {
        k: max(v[k] for v in logs)
        for k in (
            "pre_peak",
            "background_peak",
            "host_peak",
            "max_gap_s",
            "builders_peak",
            "other_tests_peak",
        )
    }
    info["median_trial_pre_peak"] = statistics.median(t["pre_peak"] for t in logs)
    info["median_trial_background_mean"] = statistics.median(
        t["background_mean"] for t in logs
    )
    info.update(accepted=len(logs), discarded=sum(v["discarded"] for v in logs))
    print(info)
    if not args.partial:
        assert len(cold) == (32 if args.short else 16)
        write_csv("timings.csv", records)
        write_csv("monitor.csv", logs)
        write_csv("activation.csv", cold[:16])
        if args.short:
            write_csv("first_count.csv", cold[16:])
        write_json("load.json", info)


if __name__ == "__main__":
    main()
