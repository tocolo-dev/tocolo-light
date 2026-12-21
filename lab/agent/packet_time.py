"""Balanced, one-process-per-method speed screen for PACKET.md."""

import argparse
import os
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise, permutations
from statistics import median

import numpy as np
import packet
import pair_check
import recheck
from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter, once
from guard_report import guard
from isolated import SingleGate
from quiet import trace
from residual_cases import pin
from traces import HERE

METHODS = (
    "before",
    "after",
    "calibrated",
    "same",
    "p14s",
    "p14x",
    "p14q",
    "p14m",
    "p14y",
    "p16",
    "p16x",
    "p16q",
    "p16y",
    "p30x",
)
PANELS = ("coding", "search", "literal")
BASE = packet.WORK / "speed"
META = BASE / "inputs.json"
PLAN = HERE / "PACKET.md"
OUTPUT = packet.OUTPUT
FOLDER = BASE / "runs"


def orders(methods):
    # An even Williams design, balanced for position and immediate predecessor.
    n = len(methods)
    assert n > 0 and n % 2 == 0
    v = [j if i % 2 else -j for i in range(n) for j in [(i + 1) // 2]]
    matrix = [[methods[(j + s) % n] for j in v] for s in range(n)]
    assert all(set(x) == set(methods) for x in zip(*matrix, strict=True))
    counts = Counter((a, b) for r in matrix for a, b in pairwise(r))
    assert counts == Counter(permutations(methods, 2))
    return matrix


def answers(i):
    return BASE / f"{i}.json"


def signature():
    return {
        "plan": digest(PLAN),
        "prior": digest(recheck.META),
        "build": digest(packet.CHECK),
        "bin": digest(packet.EXE),
        "script": digest(HERE / "packet_time.py"),
        "methods": list(METHODS),
        "inputs": {k: digest(recheck.file(k)) for k in PANELS},
        "counts": {str(i): digest(answers(i)) for i in PILOT},
        "gap_ms": GAP_MS,
    }


def prepare(jobs):
    assert len(orders(METHODS)) == 14
    assert (
        read(packet.CHECK) == packet.signature()
        and read(recheck.META) == recheck.signature()
    )
    paths = [recheck.file(g) for g in PANELS]
    rows = [s for f in paths for s in read(f)]
    assert len(rows) == 96
    path = BASE / "cases.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as out:
        for s in rows:
            b = s.encode()
            out.write(struct.pack("<I", len(b)) + b)

    def check(i):
        x = packet.verify(i, [path])
        old = read(recheck.expected(i))
        data = {g: {} for g in PANELS}
        for k in METHODS:
            reference = (
                np.concatenate([old[g] for g in PANELS])
                if k in ("before", "after")
                else x[:, packet.METHODS.index(k) - 2]
            )
            v = pair_check.values(packet.EXE, paths, i, k)
            np.testing.assert_array_equal(v, reference)
            for g, values in zip(PANELS, np.split(v, 3), strict=True):
                data[g][k] = values.tolist()
        pin(answers(i), data)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(check, PILOT))
    pin(META, signature())


def plan():
    m = orders(METHODS)
    combinations = [(g, i) for g in PANELS for i in PILOT]
    spec = digest(META)
    for j in range(len(m)):
        t = (5 * j) % len(combinations)
        for g, i in combinations[t:] + combinations[:t]:
            order = m[(j + PILOT.index(i) + len(PILOT) * PANELS.index(g)) % len(m)]
            job = {
                "profile": i,
                "group": g,
                "index": j,
                "order": order,
                "manifest": spec,
            }
            yield FOLDER / f"{g}-{i}-{j}.json", job


def run(report):
    assert read(META) == signature()
    monitor = OUT / (os.environ["MONITOR"] + ".jsonl")
    if not report:
        gate = SingleGate(monitor)
        clock = meter()
    data = {i: read(answers(i)) for i in PILOT}
    trials = defaultdict(list)
    for file, job in plan():
        i, g = job["profile"], job["group"]
        if not file.exists():
            assert not report
            truth = data[i][g]
            results = gate.run(
                lambda i=i, g=g, job=job, truth=truth: once(
                    [recheck.file(g)],
                    i,
                    job["order"],
                    {**truth, "y": truth["before"]},
                    clock,
                    packet.EXE,
                    gap_ms=GAP_MS,
                )
            )
            json_out(file, dict(job=job, **results))
            print("accepted", i, g, job["index"], flush=True)
        item = read(file)
        assert job == item["job"] and list(item["results"]) == job["order"]
        assert item["n"] == 32
        for x in item["results"].values():
            assert (
                x["first"]["reps"] == x["pressure"]["reps"] == 1
                and x["reuse"]["reps"] > 1
            )
        trials[g, i].append(item)
    history = trace(monitor)
    audit = guard(
        history,
        [r[0] for r in history],
        str(FOLDER.relative_to(LAB)),
        len(trials) * len(METHODS),
    )
    csv_out("guard.csv", [audit], OUTPUT)
    detailed = []
    for (g, i), t in trials.items():
        assert len(t) == len(METHODS)
        quiet = [r for r in t if r["load"]["during"]["background_peak"] <= 0.10]
        for k in METHODS:
            row = {
                "group": g,
                "profile": i,
                "method": k,
                "rotations": len(t),
                "quiet": len(quiet),
            }
            for phase in ("first", "pressure", "reuse"):
                for f in ("ns", "energy_nj", "cycles", "instructions"):
                    row[f"{phase}_{f}"] = round(
                        median(r["results"][k][phase][f] for r in t), 6
                    )
            for m in ("before", "after", "calibrated"):
                for f in ("ns", "energy_nj"):
                    num = row[f"first_{f}"]
                    den = median(r["results"][m]["first"][f] for r in t)
                    row[f"{m}_{f}_ratio"] = round(num / den, 8)
            row["quiet_ns"] = (
                round(median(r["results"][k]["first"]["ns"] for r in quiet), 6)
                if len(quiet) >= 3
                else ""
            )
            detailed.append(row)
    csv_out("times.csv", detailed, OUTPUT)
    summary = []
    for name, groups in (("coding", PANELS[:1]), ("search", PANELS[1:])):
        for k in METHODS:
            part = [r for r in detailed if r["group"] in groups and r["method"] == k]
            item = {
                "panel": name,
                "method": k,
                "pairs": len(part),
                "wins": sum(r["before_ns_ratio"] < 1 for r in part),
            }
            for f in (
                "first_ns",
                "first_energy_nj",
                "pressure_ns",
                "reuse_ns",
                "first_cycles",
                "first_instructions",
                "before_ns_ratio",
                "after_ns_ratio",
                "calibrated_ns_ratio",
                "before_energy_nj_ratio",
                "calibrated_energy_nj_ratio",
            ):
                item[f] = round(median(r[f] for r in part), 8)
            summary.append(item)
            print(
                name,
                k,
                round(item["first_ns"]),
                "ns",
                round(item["before_ns_ratio"], 3),
                "vs before",
            )
    csv_out("summary.csv", summary, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("prepare", "measure", "report"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "prepare":
        prepare(a.jobs)
    else:
        run(a.op == "report")
