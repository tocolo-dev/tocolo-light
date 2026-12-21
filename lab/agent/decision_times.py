"""Compare complete budget decisions, including exact work on flagged turns."""

import argparse
import json
import os
import time

import agent_times as first
import decision as trial
import energy
from adapt_inputs import read
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from first_pass import meter, observation
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from traces import HERE
from truth import MODELS

MED = first.MED
ROOT = trial.DIR / "times"


def inputs():
    verify_export()
    assert read(trial.PINS) == trial.meta()
    return {(p, i): read(trial.files(p, i)[1]) for p in trial.BUDGETS for i in MODELS}


def path(p, i, r):
    return ROOT / p / f"{i}-{r}.json"


def spec(p, i, r):
    return {
        "panel": p,
        "profile": i,
        "index": r,
        "order": first.order(i, p, r, trial.METHODS),
        "threads": 4,
        "gap_ms": first.GAP_MS,
        "inputs": digest(trial.PINS),
        "timing": digest(HERE / "decision_times.py"),
        "protocol": digest(HERE / "agent_times.py"),
    }


def once(job, target, read_meter):
    data = {}
    for k in job["order"]:
        time.sleep(job["gap_ms"] / 1000)
        with trial.worker(job["panel"], job["profile"], k) as (pid, n, cmd):
            assert n == len(target["growth"])
            seeds = len(target["counts"])
            init = observation(read_meter, pid, cmd, "seed", 1, seeds)
            step = observation(read_meter, pid, cmd, "advance", 1, n)
            if k == "stream":
                assert cmd("initial", 0) == target["counts"]
            assert cmd("values", 0) == target["answers"][k]
            noise = [observation(read_meter, pid, cmd, "noop", 0, n) for _ in range(5)]
            data[k] = {
                "advance": step,
                "setup_ns": cmd("setup", 0),
                "noop_nj": MED(t["energy_nj"] for t in noise),
            }
            if k == "stream":
                data[k]["seed"] = init
    return {"results": data}


def measure():
    values = inputs()
    meter_fn = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, op, r in first.jobs():
        p = "coding" if op == "whole" else "web"
        f = path(p, i, r)
        job = spec(p, i, r)
        if f.exists():
            assert read(f)["job"] == job
            continue
        record = gate.run(lambda job=job, p=p, i=i: once(job, values[p, i], meter_fn))
        json_out(f, {"job": job, **record})
        print("accepted", p, i, r, flush=True)


def summary(p, i, history, target):
    easier = [t for t in history if t["load"]["during"]["background_peak"] <= 0.10]

    def cost(method, field, step="advance", table=history):
        return MED(s["results"][method][step][field] for s in table)

    for k in trial.METHODS:
        s0 = cost(k, "ns")
        e0 = cost(k, "energy_nj")
        assert s0 > 0 and e0 > 0
        extras = {}
        for baseline in ("stream", "bytes", "add", "bytes_add", "fits"):
            extras["vs_" + baseline] = round(cost(baseline, "ns") / s0, 5)
            extras["energy_vs_" + baseline] = round(cost(baseline, "energy_nj") / e0, 5)
        yield {
            "panel": p,
            "profile": i,
            "method": k,
            "budget": trial.BUDGETS[p],
            "histories": len(target["counts"]),
            "decisions": len(target["growth"]),
            "rotations": len(history),
            "quiet": len(easier),
            "quiet_vs_stream": round(
                cost("stream", "ns", table=easier) / cost(k, "ns", table=easier), 5
            )
            if len(easier) >= 3
            else "",
            **{f: round(cost(k, f), 5) for f in first.FIELDS},
            "floor_nj": round(MED(t["results"][k]["noop_nj"] for t in history), 5),
            "setup_ns": round(MED(t["results"][k]["setup_ns"] for t in history)),
            "seed_ns": round(cost(k, "ns", "seed"), 5) if k == "stream" else "",
            "seed_nj": round(cost(k, "energy_nj", "seed"), 5) if k == "stream" else "",
            **extras,
        }


def report():
    values = inputs()
    host = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in host]
    loads = []
    stats = []
    for p in trial.BUDGETS:
        stage = str((ROOT / p).relative_to(LAB))
        loads.append(guard(host, times, stage, len(MODELS) * first.TRIALS))
        for i in MODELS:
            table = []
            for r in range(first.TRIALS):
                t = json.loads(path(p, i, r).read_bytes())
                assert (
                    t["job"] == spec(p, i, r)
                    and list(t["results"]) == t["job"]["order"]
                )
                for k, v in t["results"].items():
                    for field in ("advance", "seed") if k == "stream" else ("advance",):
                        assert (
                            v[field]["ns"] > 0
                            and v[field]["reps"] == 1
                            and all(v[field][f] >= 0 for f in energy.FIELDS)
                        )
                table.append(t)
            assert all(
                len({t["job"]["order"][j] for t in table}) == len(trial.METHODS)
                for j in range(first.TRIALS)
            )
            stats.extend(summary(p, i, table, values[p, i]))
    csv_out("guard.csv", loads, trial.OUTPUT)
    csv_out("times.csv", stats, trial.OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("measure", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if parser.parse_args().op == "measure":
        measure()
    report()
