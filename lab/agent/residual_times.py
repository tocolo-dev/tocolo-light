"""Time frozen sparse and flag-triggered Rust update comparisons."""

import argparse
import json
import os
import time

import agent_counts as ac
import agent_times as first
import energy
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from first_pass import meter, observation
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from traces import HERE, STEPS
from truth import MODELS

MED = first.MED


def data(study):
    panel = study.PANEL
    verify_export()
    labels, info = {}, {}
    for i in MODELS:
        panel.verify(i)
        labels[i] = ac.read(i, panel)
        assert labels[i]["hf_id_match"].all()
        info[i] = dict(
            **panel.definition(i),
            predictions=digest(panel.root / f"predictions-{i}.json"),
        )
    return info, labels


def spec(study, meta, i, r):
    return {
        "fingerprint": meta[i],
        "index": r,
        "order": first.order(i, "advance", r, study.UPDATES),
        "threads": 4,
        "gap_ms": first.GAP_MS,
        "timed": study.cases.timed,
        "driver": digest(HERE / "residual_times.py"),
        "protocol": digest(HERE / "agent_times.py"),
    }


def once(study, job, answers, read):
    results = {}
    i = job["fingerprint"]["profile"]
    for k in job["order"]:
        time.sleep(job["gap_ms"] / 1000)
        with study.PANEL.worker(i, k, timed=True) as (pid, n, cmd):
            assert n == job["timed"]
            count = n * STEPS
            seed = observation(read, pid, cmd, "seed", 1, n)
            advance = observation(read, pid, cmd, "advance", 1, count)
            assert cmd("values", 0) == answers[k][:n].T.ravel().tolist(), (i, k)
            samples = [observation(read, pid, cmd, "noop", 0, count) for _ in range(5)]
            results[k] = {
                "seed": seed,
                "advance": advance,
                "setup_ns": cmd("setup", 0),
                "noop": {f: MED(x[f] for x in samples) for f in energy.FIELDS},
            }
    return {"results": results}


def path(study, i, r):
    return study.PANEL.root / "times" / f"{i}-{r}.json"


def measure(study):
    meta, expected = data(study)
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, op, r in first.jobs():
        if op != "advance":
            continue
        job = spec(study, meta, i, r)
        f = path(study, i, r)
        if f.exists():
            assert json.loads(f.read_bytes())["job"] == job
            continue
        trial = gate.run(lambda job=job, i=i: once(study, job, expected[i], read))
        json_out(f, {"job": job, **trial})
        print("accepted", i, r, flush=True)


def summary(study, i, trials):
    quiet = [t for t in trials if t["load"]["during"]["background_peak"] <= 0.10]
    for k in study.UPDATES:
        values = [t["results"][k] for t in trials]
        yield {
            "profile": i,
            "method": k,
            "rotations": len(trials),
            **{f: round(MED(t["advance"][f] for t in values), 4) for f in first.FIELDS},
            **first.speed(trials, "stream", k, "advance"),
            "vs_rolling": first.speed(trials, "rolling", k, "advance")["speed"],
            "quiet": len(quiet),
            "quiet_speed": first.speed(quiet, "stream", k, "advance")["speed"]
            if len(quiet) >= 3
            else "",
            "noop_nj": round(MED(t["noop"]["energy_nj"] for t in values), 4),
            "setup_ns": round(MED(t["setup_ns"] for t in values)),
            "seed_ns": round(MED(t["seed"]["ns"] for t in values), 4),
        }


def report(study):
    root = study.PANEL.root / "times"
    meta, _ = data(study)
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    load = guard(history, times, str(root.relative_to(LAB)), len(MODELS) * first.TRIALS)
    rows = []
    for i in MODELS:
        trials = []
        for r in range(first.TRIALS):
            t = json.loads(path(study, i, r).read_bytes())
            assert t["job"] == spec(study, meta, i, r)
            assert list(t["results"]) == t["job"]["order"]
            for costs in t["results"].values():
                for op in ("seed", "advance"):
                    assert costs[op]["ns"] > 0 and costs[op]["reps"] == 1
                    assert all(costs[op][f] >= 0 for f in first.FIELDS)
            trials.append(t)
        rows.extend(summary(study, i, trials))
    csv_out("times.csv", rows, study.PANEL.output)
    csv_out("guard.csv", [load], study.PANEL.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("measure", "report"))
    p.add_argument(
        "--warnings", action="store_true", help="Replay all 128 fourth-panel issues"
    )
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    args = p.parse_args()
    if args.warnings:
        import warning_eval as study
    else:
        import residual_eval as study
    if args.op == "measure":
        measure(study)
    report(study)
