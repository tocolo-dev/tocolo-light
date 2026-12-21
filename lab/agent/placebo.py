"""Identical Rust processes with alternating dummy labels. No fitting."""

import argparse
import os
from statistics import median

import family_fit
import staging
from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest
from cache_lab import HERE as CACHE
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter, once
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from residual_cases import pin
from traces import HERE, REPORT, ROOT

FOLDER = ROOT / "placebo"
OUTPUT = REPORT / "placebo"
GROUPS = ("size256", "size4096", "size65536", "search")
ORDER = ("a", "b")
ROUNDS = 16


def measures(group, profile, clock, values, order):
    expected = {"y": values, "before": values}
    data = {}
    for label in order:
        r = once(
            [staging.file(group)],
            profile,
            ["before"],
            expected,
            clock,
            staging.EXE,
            gap_ms=GAP_MS,
        )
        assert r["n"] == len(values) and r["results"]["before"]["first"]["reps"] == 1
        data[label] = r["results"]["before"]["first"]
    return {"observed": data}


def setup():
    source = staging.FOLDER / "manifest.json"
    spec = read(source)
    assert spec["binary"] == digest(staging.EXE)
    assert spec["gap_ms"] == GAP_MS and spec["clock"] == digest(CACHE / "first_pass.py")
    assert spec["tables"] == digest(family_fit.PINS)
    hashes = read(family_fit.PINS)["tables"]
    for g in GROUPS:
        assert spec["inputs"][g] == digest(staging.file(g))
    data = {}
    for i in PILOT:
        assert digest(family_fit.pack(i)) == hashes[str(i)]
        path = staging.FOLDER / f"expected-{i}.json"
        assert digest(path) == spec["counts"][str(i)]
        data[i] = read(path)
    here = FOLDER / "manifest.json"
    pin(
        here,
        {
            "binary": spec["binary"],
            "source": digest(source),
            "plan": digest(HERE / "PLACEBO.md"),
            "script": digest(HERE / "placebo.py"),
            "method": "before",
            "rotations": ROUNDS,
        },
    )
    return digest(here), data


def summarize(g, i, measurements):
    rows = []
    for field in ("ns", "energy_nj", "cycles", "instructions"):
        row = {"group": g, "profile": i, "field": field, "rotations": len(measurements)}
        for label in ORDER:
            for order in ("both", *ORDER):
                sample = [
                    t["observed"][label][field]
                    for t in measurements
                    if order == "both" or t["job"]["order"][0] == order
                ]
                assert len(sample) == (ROUNDS if order == "both" else ROUNDS // 2)
                row[f"{label}_{order}"] = round(median(sample), 6)
        for index in range(2):
            row[("first", "second")[index]] = round(
                median(
                    t["observed"][t["job"]["order"][index]][field] for t in measurements
                ),
                6,
            )
        rows.append(row)
    return rows


def run(report):
    manifest, controls = setup()
    if not report:
        clock = meter()
        gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    pairs = [(g, i) for g in GROUPS for i in PILOT]
    matched = {p: [] for p in pairs}
    for idx in range(ROUNDS):
        offset = 5 * idx % len(pairs)
        for g, i in pairs[offset:] + pairs[:offset]:
            order = list(ORDER)
            if (idx + PILOT.index(i)) % 2:
                order.reverse()
            job = {
                "index": idx,
                "profile": i,
                "group": g,
                "order": order,
                "manifest": manifest,
            }
            path = FOLDER / "first" / f"{g}-{i}-{idx}.json"
            if not path.exists():
                assert not report
                r = gate.run(
                    lambda g=g, i=i, order=order: measures(
                        g, i, clock, controls[i][g], order
                    )
                )
                json_out(path, {"job": job, **r})
                print("accepted", g, i, idx, flush=True)
            t = read(path)
            assert t["job"] == job and list(t["observed"]) == order
            matched[g, i].append(t)
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    stage = str((FOLDER / "first").relative_to(LAB))
    result = guard(history, [r[0] for r in history], stage, ROUNDS * len(pairs))
    csv_out("guard.csv", [result], OUTPUT)
    csv_out(
        "pairs.csv",
        [r for g, i in pairs for r in summarize(g, i, matched[g, i])],
        OUTPUT,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("check", "measure", "report"))
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "check":
        print("pinned", setup()[0])
    else:
        run(args.op == "report")
