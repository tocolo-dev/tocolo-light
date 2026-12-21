"""Re-read the host observer trace before accepting any timing reports."""

import argparse
import json
import os
from collections import defaultdict
from statistics import median

from build import PIN, digest
from cache_lab import LAB, OUT, REPORT, csv_out, json_out
from compare import EXE
from followup import EXE as FOLLOWUP
from gather import EXE as GATHER
from ordered import EXE as ORDERED
from pair_check import EXE as BALANCE
from quiet import GAP, LEAD, LIMIT, PRE, STEP, trace
from reads import EXE as READS
from scale import EXE as SCALE
from screening import EXE as FILTER
from sensitivity import SECONDS, preceding
from stand import EXE as STANDALONE
from stand_start import TEST as STARTUP
from timings import check

STAGES = {
    "layout": 4,
    "race/screen": 20,
    "race/deeper": 28,
    "thermal-trials/dev": 100,
    "spread-trials": 48,
    "trim/timing": 70,
    "measured/development": 9,
    "measured/fresh": 196,
    "bursts": 32,
    "launch": 48,
    "engine/times": 70,
    "quartet-screen/times": 42,
    "followup/first": 160,
    "followup/isolated": 80,
    "standalone/first": 216,
    "standalone/isolated": 216,
    "standlaunch": 24,
    "filter": 432,
    "ordered": 480,
    "balance/first": 252,
    "reads": 168,
    "scale/first": 364,
    "gather/first": 308,
}


def sensitivity(stage):
    # Repeat the first-pass calculation on complete rotations only. Include
    # sparse cells with no estimates rather than dropping them silently.
    groups = defaultdict(list)
    for path in sorted((LAB / stage).glob("*.json")):
        r = json.loads(path.read_bytes())
        job = r["job"]
        groups[job["profile"], job["group"]].append(r)
    for (profile, group), trials in sorted(groups.items()):
        quiet = [r for r in trials if r["load"]["during"]["background_peak"] <= 0.10]

        def times(sample):
            return {
                k: median(r["results"][k]["first"]["ns"] for r in sample)
                for k in sample[0]["results"]
            }

        all_times = times(trials)
        subset = times(quiet) if len(quiet) >= 3 else None
        for k, v in sorted(all_times.items()):
            yield {
                "stage": stage,
                "profile": profile,
                "group": group,
                "method": k,
                "trials": len(trials),
                "quiet": len(quiet),
                "all_ns": round(v, 6),
                "all_ratio": round(all_times["regular"] / v, 6),
                "quiet_ns": round(subset[k], 6) if subset else "",
                "quiet_ratio": round(subset["regular"] / subset[k], 6)
                if subset
                else "",
            }


def guard(history, times, stage, expected):
    root = LAB / stage
    files = sorted(root.glob("*.json"))
    if len(files) != expected:
        raise ValueError(f"{stage} has {len(files)} of {expected} trials")
    runs = []
    for file in files:
        trial = json.loads(file.read_bytes())
        current = check(trial, times, history)
        before = preceding(history, times, trial["load"]["during"]["start"])
        assert before.get("build_free"), (stage, file.name, before)
        assert current["max_gap_s"] <= GAP
        assert not current["builders_peak"] and not current["other_tests_peak"]
        runs.append(dict(**current, preceding_background=before["max_background"]))
    peaks = {
        k: round(max(x[k] for x in runs), 6)
        for k in (
            "pre_peak",
            "background_peak",
            "host_peak",
            "preceding_background",
            "max_gap_s",
            "builders_peak",
            "other_tests_peak",
        )
    }
    return dict(
        stage=stage,
        accepted=len(runs),
        discarded=sum(x["discarded"] for x in runs),
        within15=sum(
            max(x["preceding_background"], x["background_peak"]) <= PRE for x in runs
        ),
        **peaks,
        median_background=round(median(x["background_mean"] for x in runs), 6),
        monitored_s=round(sum(x["monitored_s"] for x in runs), 3),
    )


def report(partial):
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    stages = []
    for name, n in STAGES.items():
        if partial and len(list((LAB / name).glob("*.json"))) != n:
            continue
        result = guard(history, times, name, n)
        print(
            name,
            result["accepted"],
            result["discarded"],
            result["background_peak"],
            flush=True,
        )
        stages.append(result)
    if partial:
        return
    csv_out("guard.csv", stages)
    csv_out(
        "sensitivity.csv",
        [
            row
            for stage in (
                "measured/fresh",
                "followup/first",
                "standalone/first",
                "balance/first",
                "reads",
                "scale/first",
                "gather/first",
            )
            for row in sensitivity(stage)
        ],
    )
    json_out(
        REPORT / "guard.json",
        dict(
            reference=PIN,
            binary=digest(EXE),
            followup_binary=digest(FOLLOWUP),
            standalone_binary=digest(STANDALONE),
            startup_binary=digest(STARTUP.exe),
            filter_binary=digest(FILTER),
            batch_binary=digest(ORDERED),
            balance_binary=digest(BALANCE),
            reads_binary=digest(READS),
            scale_binary=digest(SCALE),
            gather_binary=digest(GATHER),
            step_s=STEP,
            max_allowed_gap_s=GAP,
            preceding_s=SECONDS,
            pre_s=LEAD,
            pre_limit=PRE,
            background_limit=LIMIT,
            logical_cpus=history[-1][1],
            **{
                field: sum(row[field] for row in stages)
                for field in ("accepted", "discarded", "within15")
            },
            **{
                field: max(row[field] for row in stages)
                for field in ("background_peak", "max_gap_s", "pre_peak")
            },
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable checks")
    report(ap.parse_args().partial)
