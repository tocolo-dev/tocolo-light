"""Pair the same requests across the two Light versions and the locked challenger."""

import argparse
import os
import time
from collections import defaultdict

import energy
import head_cost as head
import isolated_matrix
import numpy as np
import packet_eval
from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest
from cache_lab import LAB, PILOT, csv_out, json_out
from guard_report import guard
from isolated import SingleGate
from labels import model
from quiet import trace
from residual_cases import pin
from traces import HERE, REPORT, ROOT

PLAN = HERE / "INDIVIDUAL.md"
WORK = ROOT / "individual"
OUTPUT = REPORT / "individual"
METHODS = ("before", "regular", "chosen", "after", "sampled", "hf")
PRESSURE = {"idle": 0, "pressure": 32}


def paired(y, a, b):
    assert a.shape == b.shape == y.shape and y.ndim == 3 and y.min() > 0
    d = a - y
    e = b - y
    transitions = []
    for name, old, new in (
        ("outside5", 20 * abs(d) > y, 20 * abs(e) > y),
        ("outside10", 10 * abs(d) > y, 10 * abs(e) > y),
        ("under5", 20 * d < -y, 20 * e < -y),
        ("under512", d <= -512, e <= -512),
    ):
        for unit, x, z in (
            ("comparison", old, new),
            ("issue", old.any(axis=(0, 1)), new.any(axis=(0, 1))),
        ):
            transitions.append(
                {
                    "event": name,
                    "unit": unit,
                    "n": x.size,
                    "resolved": int((x & ~z).sum()),
                    "persistent": int((x & z).sum()),
                    "introduced": int((~x & z).sum()),
                    "neither": int((~x & ~z).sum()),
                }
            )
    tails = []
    k = (d.size + 99) // 100
    for name, values in (("all", None), ("before", d), ("chosen", e)):
        cutoff = 0 if values is None else int(np.partition(abs(values).ravel(), -k)[-k])
        mask = np.ones_like(y, dtype=bool) if values is None else abs(values) >= cutoff
        x, z = abs(d[mask]), abs(e[mask])
        assert x.size >= k
        tails.append(
            {
                "selected_by": name,
                "threshold": cutoff,
                "n": x.size,
                "before_absolute": int(x.sum()),
                "chosen_absolute": int(z.sum()),
                "before_mean": round(float(x.mean()), 6),
                "chosen_mean": round(float(z.mean()), 6),
                "before_median": float(np.median(x)),
                "chosen_median": float(np.median(z)),
                "better": int((z < x).sum()),
                "tied": int((z == x).sum()),
                "worse": int((z > x).sum()),
            }
        )
    return transitions, tails


def errors():
    transitions, tails = [], []
    for p in head.PATHS:
        scores = packet_eval.predictions(p)
        v, w = paired(scores["regular"], scores["before"], scores["chosen"])
        transitions.extend(dict(panel=p, **r) for r in v)
        tails.extend(dict(panel=p, **r) for r in w)
    csv_out("transitions.csv", transitions, OUTPUT)
    csv_out("tails.csv", tails, OUTPUT)


def trial(job, answers):
    p, i = job["group"], job["profile"]
    data = {}
    for method in job["order"]:
        time.sleep(GAP_MS / 1000)
        key = method + ":" + model(i)
        with energy.worker(str(head.BINARIES[method]), [head.PATHS[p]], key) as (
            _,
            n,
            cmd,
        ):
            assert n == 32
            v = cmd("burst", 256 + job["mib"])
            assert len(v) == n and min(v) > 0
            np.testing.assert_array_equal(cmd(method, 0), answers[i][p][method])
            data[method] = v
    return {"n": 32, "results": data}


def summarize(trials, expected):
    # Median across balanced launches first. Each distinct request gets one vote.
    t = {k: np.median([v["results"][k] for v in trials], axis=0) for k in METHODS}
    y = np.array(expected["regular"], dtype="i8")
    d = abs(y - expected["before"])
    assert y.shape == (32,) and len(trials) == len(METHODS)
    for k, x in t.items():
        assert x.shape == y.shape and x.min() > 0
        e = abs(y - expected[k])
        speed = t["regular"] / x
        faster = x < t["before"]
        yield {
            "method": k,
            "n": len(y),
            "rounds": len(trials),
            "p50_ns": float(np.median(x)),
            "p95_ns": float(np.quantile(x, 0.95, method="higher")),
            "speed_regular": round(float(np.median(speed)), 6),
            "speed_sampled": round(float(np.median(t["sampled"] / x)), 6),
            "speed_before": round(float(np.median(t["before"] / x)), 6),
            "speed_after": round(float(np.median(t["after"] / x)), 6),
            "faster_before": int(faster.sum()),
            "faster_after": int((x < t["after"]).sum()),
            "tenfold": int((speed >= 10).sum()),
            "within5": int((20 * e <= y).sum()),
            "both": int(((speed >= 10) & (20 * e <= y)).sum()),
            "faster_equal_or_better": int((faster & (e <= d)).sum()),
        }


def run(report):
    assert read(head.META) == head.signature()
    monitor = OUT / (os.environ["MONITOR"] + ".jsonl")
    gate = None if report else SingleGate(monitor)
    answers = {i: read(head.file(i)) for i in PILOT}
    rows = []
    for name, mib in PRESSURE.items():
        base = WORK / name
        stamp = {
            "head": digest(head.META),
            "pressure": mib,
            "plan": digest(PLAN),
            "gap": GAP_MS,
            "source": digest(HERE / "individual.py"),
            "methods": list(METHODS),
        }
        if not report:
            pin(base / "inputs.json", stamp)
        assert read(base / "inputs.json") == stamp
        groups = defaultdict(list)
        for path, job in isolated_matrix.plan(base, tuple(head.PATHS), METHODS):
            job["mib"] = mib
            if not path.exists():
                assert gate is not None
                item = gate.run(lambda job=job: trial(job, answers))
                json_out(path, dict(job=job, **item))
                print(
                    "accepted",
                    name,
                    job["group"],
                    job["profile"],
                    job["index"],
                    flush=True,
                )
            data = read(path)
            assert data["job"] == job and data["n"] == 32
            assert list(data["results"]) == job["order"]
            groups[job["group"], job["profile"]].append(data)
        for (p, i), values in groups.items():
            rows.extend(
                dict(panel=p, profile=i, mib=mib, **row)
                for row in summarize(values, answers[i][p])
            )
    h = trace(monitor)
    t = [r[0] for r in h]
    csv_out(
        "guard.csv",
        [
            guard(
                h,
                t,
                str((WORK / name / "runs").relative_to(LAB)),
                len(METHODS) * len(PILOT) * len(head.PATHS),
            )
            for name in PRESSURE
        ],
        OUTPUT,
    )
    csv_out("times.csv", rows, OUTPUT)


def test():
    y = np.full((2, 1, 4), 100, dtype="i8")
    a = y + [[[5, -6, 6, -10]], [[10, 0, 0, -11]]]
    b = y + [[[-6, 7, 4, 0]], [[10, -11, 1, 0]]]
    v, w = paired(y, a, b)
    assert [v[0][k] for k in ("resolved", "persistent", "introduced", "neither")] == [
        3,
        2,
        2,
        1,
    ]
    assert v[1]["resolved"] == 2 and v[1]["persistent"] == 2 and v[1]["introduced"] == 0
    assert v[2]["resolved"] == v[2]["introduced"] == 1
    assert w[1]["threshold"] == 11 and w[1]["chosen_absolute"] == 0
    assert w[2]["threshold"] == 11 and w[2]["before_absolute"] == 0
    r = {
        k: [100 if k == "regular" else 9 if k == "chosen" else 10] * 32 for k in METHODS
    }
    truth = {
        k: [105 if k == "before" else 95 if k == "chosen" else 100] * 32
        for k in METHODS
    }
    stats = list(summarize([{"results": r}] * 6, truth))
    assert stats[0]["both"] == stats[2]["faster_equal_or_better"] == 32
    assert stats[1]["both"] == 0 and stats[2]["both"] == 32


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("test", "errors", "measure", "report"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    test()
    if args.op == "errors":
        errors()
    if args.op in ("measure", "report"):
        run(args.op == "report")
