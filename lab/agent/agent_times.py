"""Run and independently audit fresh one-shot and stateful measurements."""

import argparse
import json
import os
import statistics
import time

import agent_counts as counts
import energy
from build import OUT, digest, verify_export
from cache_lab import LAB, csv_out, json_out
from first_pass import meter, observation
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from traces import HERE, REPORT, ROOT, STEPS, TIMED
from truth import MODELS, verify

TRIALS = 11
GAP_MS = 70
OPS = {"whole": counts.WHOLE, "advance": counts.APPEND}
FIELDS = ("ns", *energy.FIELDS)
MED = statistics.median


def order(i, op, r, methods):
    start = (r + MODELS.index(i)) % len(methods)
    return list(methods[start:] + methods[:start])


def jobs():
    for r in range(TRIALS):
        model_order = MODELS[r % len(MODELS) :] + MODELS[: r % len(MODELS)]
        for i in model_order:
            for op in list(OPS)[:: 1 if (r + i) % 2 else -1]:
                yield i, op, r


def counts_hash(i):
    return digest(ROOT / f"predictions-{i}.json")


def manifest():
    verify_export()
    info = {}
    for i in MODELS:
        verify(i)
        counts.read(i)
        info[i] = dict(**counts.definition(i), predictions=counts_hash(i))
    return info


def once(op, i, methods, expected, read):
    results = {}
    for k in methods:
        time.sleep(GAP_MS / 1000)
        with counts.worker(i, k, timed=True) as (pid, n, cmd):
            assert n == TIMED
            r = {}
            if op == "whole":
                r["whole"] = observation(read, pid, cmd, op, 1, n)
                values = cmd("values", 0)[:n]
                truth = expected[k][:n, -1].tolist()
            else:
                r["seed"] = observation(read, pid, cmd, "seed", 1, n)
                r["advance"] = observation(read, pid, cmd, op, 1, n * STEPS)
                values = cmd("values", 0)
                truth = expected[k][:n].T.ravel().tolist()
            assert values == truth, (i, op, k)
            r["setup_ns"] = cmd("setup", 0)
            floor = [
                observation(
                    read, pid, cmd, "noop", 0, n if op == "whole" else n * STEPS
                )
                for _ in range(5)
            ]
            r["noop"] = {f: MED(x[f] for x in floor) for f in energy.FIELDS}
            results[k] = r
    return {"results": results}


def spec(meta, i, op, r):
    return {
        "fingerprint": meta[i],
        "index": r,
        "op": op,
        "order": order(i, op, r, OPS[op]),
        "threads": 4,
        "gap_ms": GAP_MS,
        "timed": TIMED,
        "driver": digest(HERE / "agent_times.py"),
    }


def path(i, op, r):
    return ROOT / "times" / op / f"{i}-{r}.json"


def measure():
    meta = manifest()
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    predictions = {i: counts.read(i) for i in MODELS}
    for i, op, r in jobs():
        job = spec(meta, i, op, r)
        f = path(i, op, r)
        if f.exists():
            assert json.loads(f.read_bytes())["job"] == job
            continue
        trial = gate.run(
            lambda op=op, i=i, job=job: once(op, i, job["order"], predictions[i], read)
        )
        json_out(f, {"job": job, **trial})
        print("accepted", op, i, r, flush=True)
    report()


def speed(table, base, k, op):
    def times(tech):
        return [t["results"][tech][op]["ns"] for t in table]

    y = times(base)
    x = times(k)
    ratios = [b / a for b, a in zip(y, x, strict=True)]
    return {
        "speed": round(MED(y) / MED(x), 4),
        "paired_speed": round(MED(ratios), 4),
        "min_speed": round(min(ratios), 4),
        "max_speed": round(max(ratios), 4),
    }


def summary(table, methods, i, op):
    for k in methods:
        base = "regular" if op == "whole" else "stream"
        values = [t["results"][k] for t in table]

        def series(f, k=k):
            return [t["results"][k][op][f] for t in table]

        def duration(t, k):
            times = t["results"][k]
            total = STEPS * times[op]["ns"]
            if k in counts.SEEDED:
                total += t["results"]["regular"]["seed"]["ns"]
            return total + times["seed"]["ns"]

        cost = ratio = ""
        quiet = [t for t in table if t["load"]["during"]["background_peak"] <= 0.10]
        if op == "advance":
            cost = round(MED(duration(t, k) for t in table), 3)
            ratio = round(MED(duration(t, base) for t in table) / cost, 4)
        yield dict(
            profile=i,
            method=k,
            operation=op,
            rotations=len(table),
            **{f: round(MED(series(f)), 4) for f in FIELDS},
            min_ns=round(min(series("ns")), 4),
            max_ns=round(max(series("ns")), 4),
            base=base,
            **speed(table, base, k, op),
            energy_ratio=round(
                MED(series("energy_nj", base)) / MED(series("energy_nj")), 5
            )
            if MED(series("energy_nj")) > 0
            else "",
            noop_nj=round(MED(v["noop"]["energy_nj"] for v in values), 4)
            if op != "seed"
            else "",
            setup_ns=round(MED(v["setup_ns"] for v in values)),
            timed_within10=len(quiet),
            quiet_speed=speed(quiet, base, k, op)["speed"] if len(quiet) >= 3 else "",
            from_scratch_episode_ns=cost,
            from_scratch_speed=ratio,
        )


def report():
    meta = manifest()
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    guards = []
    out = []
    for op, methods in OPS.items():
        stage = str((ROOT / "times" / op).relative_to(LAB))
        guards.append(guard(history, times, stage, len(MODELS) * TRIALS))
        for i in MODELS:
            table = []
            for r in range(TRIALS):
                trial = json.loads(path(i, op, r).read_bytes())
                assert trial["job"] == spec(meta, i, op, r)
                assert list(trial["results"]) == trial["job"]["order"]
                for value in trial["results"].values():
                    for x in ("seed", "advance") if op == "advance" else ("whole",):
                        assert value[x]["ns"] > 0 and value[x]["reps"] == 1
                        assert all(value[x][f] >= 0 for f in FIELDS)
                table.append(trial)
            out.extend(summary(table, methods, i, op))
            if op == "advance":
                out.extend(summary(table, methods, i, "seed"))
    csv_out("times.csv", out, REPORT)
    csv_out("guard.csv", guards, REPORT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("measure", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    if ap.parse_args().op == "measure":
        measure()
    else:
        report()
