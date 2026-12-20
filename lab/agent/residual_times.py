"""Time the frozen full-coverage sparse Rust update comparison."""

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
from residual_eval import PANEL, UPDATES
from traces import HERE, STEPS, TIMED
from truth import MODELS

ROOT = PANEL.root / "times"
MED = first.MED


def data():
    verify_export()
    labels, info = {}, {}
    for i in MODELS:
        PANEL.verify(i)
        labels[i] = ac.read(i, PANEL)
        assert labels[i]["hf_id_match"].all()
        info[i] = dict(
            **PANEL.definition(i),
            predictions=digest(PANEL.root / f"predictions-{i}.json"),
        )
    return info, labels


def spec(meta, i, r):
    return {
        "fingerprint": meta[i],
        "index": r,
        "order": first.order(i, "advance", r, UPDATES),
        "threads": 4,
        "gap_ms": first.GAP_MS,
        "timed": TIMED,
        "driver": digest(HERE / "residual_times.py"),
        "protocol": digest(HERE / "agent_times.py"),
    }


def once(job, answers, read):
    results = {}
    i = job["fingerprint"]["profile"]
    for k in job["order"]:
        time.sleep(job["gap_ms"] / 1000)
        with PANEL.worker(i, k, timed=True) as (pid, n, cmd):
            assert n == TIMED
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


def path(i, r):
    return ROOT / f"{i}-{r}.json"


def measure():
    meta, expected = data()
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, op, r in first.jobs():
        if op != "advance":
            continue
        job = spec(meta, i, r)
        f = path(i, r)
        if f.exists():
            assert json.loads(f.read_bytes())["job"] == job
            continue
        trial = gate.run(lambda job=job, i=i: once(job, expected[i], read))
        json_out(f, {"job": job, **trial})
        print("accepted", i, r, flush=True)


def summary(i, trials):
    quiet = [t for t in trials if t["load"]["during"]["background_peak"] <= 0.10]
    for k in UPDATES:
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


def report():
    meta, _ = data()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    load = guard(history, times, str(ROOT.relative_to(LAB)), len(MODELS) * first.TRIALS)
    rows = []
    for i in MODELS:
        trials = []
        for r in range(first.TRIALS):
            t = json.loads(path(i, r).read_bytes())
            assert t["job"] == spec(meta, i, r)
            assert list(t["results"]) == t["job"]["order"]
            for costs in t["results"].values():
                for op in ("seed", "advance"):
                    assert costs[op]["ns"] > 0 and costs[op]["reps"] == 1
                    assert all(costs[op][f] >= 0 for f in first.FIELDS)
            trials.append(t)
        rows.extend(summary(i, trials))
    csv_out("times.csv", rows, PANEL.output)
    csv_out("guard.csv", [load], PANEL.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("measure", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    if p.parse_args().op == "measure":
        measure()
    report()
