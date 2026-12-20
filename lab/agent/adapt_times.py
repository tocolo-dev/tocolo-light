"""First traversal of 32 histories with 32 or eight updates. Validate each result."""

import argparse
import json
import os
import time

import adapt_eval
import adapt_worker as rust
import agent_counts as ac
import agent_times as first
import energy
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from first_pass import meter, observation
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from traces import HERE, TIMED
from truth import MODELS

SOURCE = adapt_eval.panel(32)
OPS = {"whole": rust.WHOLE, "advance": rust.UPDATE}
FINAL_OPS = {
    "whole": (
        "regular",
        "sampled",
        "hf",
        "legacy",
        "bytes4",
        "chars4",
        "pair",
        "dual_pair",
        "dual_scan",
        "fixed2",
        "fixed4",
    ),
    "advance": (
        "regular",
        "stream",
        "hf_add",
        "legacy",
        "rolling",
        "dual_roll",
        "dual_auto",
        "dual_scan",
        "bytes_add",
        "cap2",
        "cap4",
    ),
}
ROOT = SOURCE.root / "times"
MED = first.MED


def data():
    verify_export()
    rust.check()
    expected, meta = {}, {}
    for i in MODELS:
        SOURCE.verify(i)
        expected[i] = ac.read(i, SOURCE)
        assert expected[i]["hf_id_match"].all()
        meta[i] = dict(
            **SOURCE.definition(i),
            predictions=digest(SOURCE.root / f"predictions-{i}.json"),
        )
    return expected, meta


def spec(meta, i, op, r):
    return {
        "fingerprint": meta[i],
        "index": r,
        "op": op,
        "order": first.order(i, op, r, OPS[op]),
        "threads": 4,
        "timed": TIMED,
        "gap_ms": first.GAP_MS,
        "steps": SOURCE.steps,
        "protocol": digest(HERE / "agent_times.py"),
        "driver": digest(HERE / "adapt_times.py"),
    }


def once(job, answers, read):
    op = job["op"]
    i = job["fingerprint"]["profile"]
    results = {}
    for k in job["order"]:
        time.sleep(job["gap_ms"] / 1000)
        with SOURCE.worker(i, k, timed=True) as (pid, n, cmd):
            assert n == TIMED
            count = n if op == "whole" else n * SOURCE.steps
            target = answers[k][:n]
            costs = {}
            if op == "advance":
                costs["seed"] = observation(read, pid, cmd, "seed", 1, n)
            costs[op] = observation(read, pid, cmd, op, 1, count)
            y = target[:, -1] if op == "whole" else target.T.ravel()
            assert cmd("values", 0)[: y.size] == y.tolist(), (i, k, op)
            costs["setup_ns"] = cmd("setup", 0)
            floor = [observation(read, pid, cmd, "noop", 0, count) for _ in range(5)]
            costs["noop"] = {f: MED(v[f] for v in floor) for f in energy.FIELDS}
            results[k] = costs
    return {"results": results}


def path(i, op, r):
    return ROOT / op / f"{i}-{r}.json"


def measure():
    expected, meta = data()
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    for i, op, r in first.jobs():
        job = spec(meta, i, op, r)
        file = path(i, op, r)
        if file.exists():
            assert json.loads(file.read_bytes())["job"] == job
            continue
        trial = gate.run(lambda job=job, i=i: once(job, expected[i], read))
        json_out(file, {"job": job, **trial})
        print("accepted", op, i, r, flush=True)


def summary(i, op, trials):
    quiet = [t for t in trials if t["load"]["during"]["background_peak"] <= 0.10]
    base, original, calibrated = (
        ("regular", "pair", "fit_pair")
        if op == "whole"
        else ("stream", "rolling", "fit_roll")
    )
    if "dual_pair" in SOURCE.methods:
        calibrated = "dual_pair" if op == "whole" else "dual_roll"

    def episode(t, k, f):
        run = t["results"]
        cost = run[k]["seed"][f] + SOURCE.steps * run[k]["advance"][f]
        if k in SOURCE.seeded:
            cost += run["regular"]["seed"][f]
        return cost

    def mid(k, f, phase=op):
        return MED(t["results"][k][phase][f] for t in trials)

    for k in OPS[op]:
        scratch = {}
        if op == "advance":
            total = MED(episode(t, k, "ns") for t in trials)
            scratch = {
                "from_scratch_episode_ns": round(total, 4),
                "from_scratch_speed": round(
                    MED(episode(t, base, "ns") for t in trials) / total, 4
                ),
                "from_scratch_energy_nj": round(
                    MED(episode(t, k, "energy_nj") for t in trials), 4
                ),
                "seed_ns": round(mid(k, "ns", "seed"), 4),
                "seed_nj": round(mid(k, "energy_nj", "seed"), 4),
                "exact_seed_ns": round(mid("regular", "ns", "seed"), 4),
            }
        else:
            scratch = dict.fromkeys(
                (
                    "from_scratch_episode_ns",
                    "from_scratch_speed",
                    "from_scratch_energy_nj",
                    "seed_ns",
                    "seed_nj",
                    "exact_seed_ns",
                ),
                "",
            )
        timings = [t["results"][k][op]["ns"] for t in trials]
        yield {
            "profile": i,
            "method": k,
            "operation": op,
            "rotations": len(trials),
            "items": TIMED * (SOURCE.steps if op == "advance" else 1),
            **{f: round(mid(k, f), 4) for f in first.FIELDS},
            "min_ns": round(min(timings), 4),
            "max_ns": round(max(timings), 4),
            **first.speed(trials, base, k, op),
            "vs_original": first.speed(trials, original, k, op)["speed"],
            "vs_selected": first.speed(trials, calibrated, k, op)["speed"],
            "quiet": len(quiet),
            "quiet_speed": first.speed(quiet, base, k, op)["speed"]
            if len(quiet) >= 3
            else "",
            "setup_ns": round(MED(t["results"][k]["setup_ns"] for t in trials)),
            "noop_nj": round(mid(k, "energy_nj", "noop"), 4),
            **scratch,
        }


def report():
    _, meta = data()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    guards, rows = [], []
    for op in OPS:
        stage = str((ROOT / op).relative_to(LAB))
        guards.append(guard(history, times, stage, len(MODELS) * first.TRIALS))
        for i in MODELS:
            trials = []
            for r in range(first.TRIALS):
                t = json.loads(path(i, op, r).read_bytes())
                assert t["job"] == spec(meta, i, op, r)
                assert list(t["results"]) == t["job"]["order"]
                for costs in t["results"].values():
                    for kind in ("seed", "advance") if op == "advance" else ("whole",):
                        assert costs[kind]["ns"] > 0 and costs[kind]["reps"] == 1
                        assert all(costs[kind][f] >= 0 for f in first.FIELDS)
                trials.append(t)
            rows.extend(summary(i, op, trials))
    csv_out("times.csv", rows, SOURCE.output)
    csv_out("guard.csv", guards, SOURCE.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("measure", "report"))
    p.add_argument("--prospect", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    args = p.parse_args()
    if args.prospect:
        from language_eval import prospect

        SOURCE = prospect().panel("records")
        OPS = FINAL_OPS
        ROOT = SOURCE.root / "times"
        assert all(len(order) == first.TRIALS for order in OPS.values())
        assert all(k in SOURCE.methods for order in OPS.values() for k in order)
    if args.op == "measure":
        measure()
    report()
