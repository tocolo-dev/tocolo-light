"""Time the fixed hypotheses from CONFIRM.md on the issue-disjoint panel."""

import argparse
import json
import os
import time

import agent_counts as ac
import agent_times as first
import energy
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from confirm import NEXT, UPDATE, WHOLE
from first_pass import meter, observation
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from traces import HERE, STEPS, TIMED
from truth import MODELS

OPS = {"whole": WHOLE, "advance": UPDATE}
ROOT = NEXT.root / "times"


def data():
    verify_export()
    info = {}
    for i in MODELS:
        NEXT.verify(i)
        assert ac.read(i, NEXT)["hf_id_match"].all()
        info[i] = dict(
            **NEXT.definition(i),
            predictions=digest(NEXT.root / f"predictions-{i}.json"),
        )
    return info


def spec(meta, i, op, r):
    return {
        "fingerprint": meta[i],
        "index": r,
        "op": op,
        "order": first.order(i, op, r, OPS[op]),
        "threads": 4,
        "gap_ms": first.GAP_MS,
        "timed": TIMED,
        "driver": digest(HERE / "confirm_times.py"),
        "protocol": digest(HERE / "agent_times.py"),
    }


def once(job, expected, read):
    results = {}
    op = job["op"]
    i = job["fingerprint"]["profile"]
    for k in job["order"]:
        time.sleep(job["gap_ms"] / 1000)
        with NEXT.worker(i, k, timed=True) as (pid, n, cmd):
            assert n == TIMED
            count = n if op == "whole" else n * STEPS
            rows = expected[k][:n]
            costs = {}
            if op == "advance":
                costs["seed"] = observation(read, pid, cmd, "seed", 1, n)
            costs[op] = observation(read, pid, cmd, op, 1, count)
            want = rows[:, -1] if op == "whole" else rows.T.ravel()
            assert cmd("values", 0)[: want.size] == want.tolist(), (i, op, k)
            costs["setup_ns"] = cmd("setup", 0)
            floor = [observation(read, pid, cmd, "noop", 0, count) for _ in range(5)]
            costs["noop"] = {f: first.MED(x[f] for x in floor) for f in energy.FIELDS}
            results[k] = costs
    return {"results": results}


def path(i, op, r):
    return ROOT / op / f"{i}-{r}.json"


def measure():
    meta = data()
    answers = {i: ac.read(i, NEXT) for i in MODELS}
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, op, r in first.jobs():
        file = path(i, op, r)
        job = spec(meta, i, op, r)
        if file.exists():
            assert json.loads(file.read_bytes())["job"] == job
            continue
        result = gate.run(lambda job=job, i=i: once(job, answers[i], read))
        json_out(file, {"job": job, **result})
        print("accepted", op, i, r, flush=True)


def report():
    meta = data()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    guards = []
    out = []
    for op, methods in OPS.items():
        stage = str((ROOT / op).relative_to(LAB))
        guards.append(guard(history, times, stage, len(MODELS) * first.TRIALS))
        for i in MODELS:
            trials = []
            for r in range(first.TRIALS):
                trial = json.loads(path(i, op, r).read_bytes())
                assert trial["job"] == spec(meta, i, op, r)
                assert list(trial["results"]) == trial["job"]["order"]
                for value in trial["results"].values():
                    for x in ("seed", "advance") if op == "advance" else ("whole",):
                        assert value[x]["ns"] > 0 and value[x]["reps"] == 1
                        assert all(value[x][f] >= 0 for f in first.FIELDS)
                trials.append(trial)
            out.extend(first.summary(trials, methods, i, op))
            if op == "advance":
                out.extend(first.summary(trials, methods, i, "seed"))
    csv_out("times.csv", out, NEXT.output)
    csv_out("guard.csv", guards, NEXT.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("measure", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    if parser.parse_args().op == "measure":
        measure()
    report()
