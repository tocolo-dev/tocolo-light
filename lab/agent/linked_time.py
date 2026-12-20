"""Verify and measure eager Rust stream updates, including fragmented writes."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import agent_times as first
import energy
import linked
import numpy as np
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from confirm import NEXT
from first_pass import meter, observation
from fragments import split
from guard_report import guard
from isolated import SingleGate
from labels import model
from quiet import trace
from traces import HERE, STEPS, TIMED
from truth import MODELS, encoder, table

ROOT = NEXT.root / "integrated"
WRITES = (1, 64)
METHODS = (
    "regular",
    "stream",
    "legacy",
    "rolling",
    "prototype",
    "auto",
    "scan",
    "exact_add",
    "hf_add",
    "bytes_add",
)
MED = first.MED


def files(i, w):
    return ROOT / f"input-{i}-{w}.json", ROOT / f"answers-{i}-{w}.json"


def worker(i, k, file):
    paths = [file, table(i)] if k == "hf_add" else [file]
    exe, name = (NEXT.exe, "rolling") if k == "prototype" else (linked.EXE, k)
    return energy.worker(str(exe), paths, name + ":" + model(i))


def definition(i, w):
    return dict(
        **NEXT.definition(i),
        integrated=digest(linked.EXE),
        writes=w,
        input=digest(files(i, w)[0]),
        parity=digest(linked.OUTPUT / "parity.csv"),
    )


def recorded(cmd, k, n):
    x = cmd("values", 0)
    return x[:n] if k == "regular" else x


def verify(i):
    NEXT.verify(i)
    answers = ac.read(i, NEXT)
    data = NEXT.episodes()[:TIMED]
    labels = answers["truth"][:TIMED]
    enc = encoder(i)
    rows = []
    for w in WRITES:
        chunks = [[p for s in x[1:] for p in split(s, w)] for x in data]
        lengths = np.array([[len(s.encode()) for s in x] for x in chunks])
        addon = np.array([[len(enc(s)) for s in x] for x in chunks])
        requests = [
            [[x[0], *parts], int(y[0])]
            for x, parts, y in zip(data, chunks, labels, strict=True)
        ]
        a, b = files(i, w)
        json_out(a, requests)
        outputs = {}
        for k in METHODS:
            with worker(i, k, a) as (_, n, cmd):
                assert n == TIMED and cmd("seed", 1) > 0
                if k != "regular":
                    assert cmd("advance", 1) > 0
                outputs[k] = recorded(cmd, k, n)
            values = np.array(outputs[k]).reshape(-1, TIMED).T
            if k == "regular":
                np.testing.assert_array_equal(values, labels[:, :1])
                continue
            assert values.shape == (TIMED, STEPS * w + 1)
            if k in ("exact_add", "hf_add", "bytes_add"):
                truth = (lengths + 3) // 4 if k == "bytes_add" else addon
                np.testing.assert_array_equal(values[:, 0], labels[:, 0])
                np.testing.assert_array_equal(np.diff(values), truth, err_msg=k)
            else:
                m = "rolling" if k == "prototype" else k
                np.testing.assert_array_equal(
                    values[:, ::w], answers[m][:TIMED], err_msg=k
                )
        assert outputs["rolling"] == outputs["prototype"]
        json_out(b, {"definition": definition(i, w), "outputs": outputs})
        rows.append(
            {
                "profile": i,
                "writes": w,
                "pushes": lengths.size,
                "bytes": int(lengths.sum()),
                "median_bytes": MED(lengths.ravel()),
                "smallest": int(lengths.min()),
                "largest": int(lengths.max()),
                "answers": digest(b),
            }
        )
        print("verified", w, model(i), flush=True)
    return rows


def check(jobs):
    verify_export()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = [row for profile in pool.map(verify, MODELS) for row in profile]
    csv_out("inputs.csv", rows, linked.OUTPUT)


def inputs():
    verify_export()
    info, expected = {}, {}
    with (linked.OUTPUT / "inputs.csv").open() as f:
        pins = {(int(x["profile"]), int(x["writes"])): x for x in csv.DictReader(f)}
    for i in MODELS:
        NEXT.verify(i)
        for w in WRITES:
            _, b = files(i, w)
            row = json.loads(b.read_bytes())
            assert row["definition"] == definition(i, w)
            assert pins[i, w]["answers"] == digest(b)
            info[i, w] = dict(row["definition"], answers=digest(b))
            expected[i, w] = row["outputs"]
    return info, expected


def once(job, expected, read):
    results = {}
    meta = job["fingerprint"]
    i, w = meta["profile"], meta["writes"]
    for k in job["order"]:
        time.sleep(first.GAP_MS / 1000)
        with worker(i, k, files(i, w)[0]) as (pid, n, cmd):
            assert n == TIMED
            r = {"seed": observation(read, pid, cmd, "seed", 1, n)}
            count = n
            if k != "regular":
                count *= w * STEPS
                r["advance"] = observation(read, pid, cmd, "advance", 1, count)
            assert recorded(cmd, k, n) == expected[k], (i, w, k)
            r["setup_ns"] = cmd("setup", 0)
            floor = [observation(read, pid, cmd, "noop", 0, count) for _ in range(5)]
            r["noop"] = {f: MED(x[f] for x in floor) for f in energy.FIELDS}
            results[k] = r
    return {"results": results}


def spec(info, i, w, r):
    return {
        "fingerprint": info[i, w],
        "index": r,
        "order": first.order(i, "advance", r, METHODS),
        "threads": 4,
        "gap_ms": first.GAP_MS,
        "timed": TIMED,
        "driver": digest(HERE / "linked_time.py"),
        "protocol": digest(HERE / "agent_times.py"),
    }


def path(i, w, r):
    return ROOT / str(w) / f"{i}-{r}.json"


def measure():
    info, answers = inputs()
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, key, r in first.jobs():
        w = 1 if key == "whole" else 64
        f = path(i, w, r)
        job = spec(info, i, w, r)
        if f.exists():
            assert json.loads(f.read_bytes())["job"] == job
            continue
        result = gate.run(lambda job=job, i=i, w=w: once(job, answers[i, w], read))
        json_out(f, {"job": job, **result})
        print("accepted", i, w, r, flush=True)


def summary(trials, i, w):
    def episode(t, k, field):
        costs = t["results"][k]
        total = costs["seed"][field] + STEPS * w * costs["advance"][field]
        if k in ac.SEEDED or k == "prototype":
            total += t["results"]["regular"]["seed"][field]
        return total

    subset = [t for t in trials if t["load"]["during"]["background_peak"] <= 0.10]
    for k in METHODS:
        if k == "regular":
            continue
        values = [t["results"][k] for t in trials]

        def costs(field, k=k):
            return round(MED(episode(t, k, field) for t in trials), 4)

        ns = costs("ns")
        yield dict(
            profile=i,
            method=k,
            writes=w,
            pushes=TIMED * w * STEPS,
            rotations=len(trials),
            **{f: round(MED(t["advance"][f] for t in values), 4) for f in first.FIELDS},
            **first.speed(trials, "stream", k, "advance"),
            quiet=len(subset),
            quiet_speed=first.speed(subset, "stream", k, "advance")["speed"]
            if len(subset) >= 3
            else "",
            setup_ns=round(MED(t["setup_ns"] for t in values)),
            noop_nj=round(MED(t["noop"]["energy_nj"] for t in values), 4),
            seed_ns=round(MED(t["seed"]["ns"] for t in values), 4),
            exact_seed_ns=round(
                MED(t["results"]["regular"]["seed"]["ns"] for t in trials), 4
            ),
            from_scratch_episode_ns=ns,
            from_scratch_energy_nj=costs("energy_nj"),
            from_scratch_speed=round(costs("ns", "stream") / ns, 4),
        )


def report():
    info, _ = inputs()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    guards, out = [], []
    for w in WRITES:
        stage = str((ROOT / str(w)).relative_to(LAB))
        guards.append(guard(history, times, stage, len(MODELS) * first.TRIALS))
        for i in MODELS:
            trials = []
            for r in range(first.TRIALS):
                t = json.loads(path(i, w, r).read_bytes())
                assert t["job"] == spec(info, i, w, r)
                assert list(t["results"]) == t["job"]["order"]
                for k, costs in t["results"].items():
                    for op in ("seed",) if k == "regular" else ("seed", "advance"):
                        assert costs[op]["ns"] > 0 and costs[op]["reps"] == 1
                        assert all(costs[op][f] >= 0 for f in first.FIELDS)
                trials.append(t)
            out.extend(summary(trials, i, w))
    csv_out("times.csv", out, linked.OUTPUT)
    csv_out("guard.csv", guards, linked.OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("check", "measure", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    if args.op == "check":
        check(args.jobs)
    else:
        if args.op == "measure":
            measure()
        report()
