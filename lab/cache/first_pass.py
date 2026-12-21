"""Matched first, repeated and pressure sweeps in separate fresh Rust processes."""

import argparse
import json
import os
import time
from statistics import median

import energy
import numpy as np
from build import PIN, digest
from cache_lab import HERE, LAB, OUT, PILOT, PROJECT, json_out
from compare import EXE, METHODS
from evaluate import reference, verify
from fresh import GROUPS, input_file
from isolated import SingleGate
from labels import inputs, model

RUNS = LAB / "measured"
TRIALS = len(METHODS)
REUSE_NS = 8_000_000
PRESSURE = 64


def meter():
    # Build under this worktree only. Use the same macOS process counters
    # as the existing energy study. No thread or CPU frequency controls.
    energy.OUT = LAB / "meter"
    energy.ROOT = PROJECT
    return energy.meter()


def observation(read, pid, cmd, op, reps, n):
    first = read(pid)
    elapsed = cmd(op, reps)
    second = read(pid)
    total = n * max(1, reps)
    result = {
        key: (b - a) / total
        for key, a, b in zip(energy.FIELDS, first, second, strict=True)
    }
    assert min(result.values()) >= 0
    return dict(ns=elapsed / total, **result, reps=reps)


def once(paths, i, order, answers, read, exe=EXE, *, gap_ms=0, length_batch=1):
    results = {}
    for k in order:
        if gap_ms:
            time.sleep(gap_ms / 1000)
        with energy.worker(str(exe), paths, k + ":" + model(i)) as (pid, n, cmd):
            assert n == len(answers["y"])
            # Setup already finished. Do not touch either the scorer or
            # the texts with a calibration count before the primary timing.
            # Length alone can finish inside a single clock tick. When
            # requested, report throughput for this control only.
            batch = length_batch if k == "bytes4" else 1
            a = observation(read, pid, cmd, k, batch, n)
            b = cmd(k, batch) / batch
            c = cmd(k, batch) / batch
            assert min(a["ns"], b, c) > 0
            setup = cmd("setup", 0)
            assert cmd("pressure", PRESSURE) == 0
            disturbed = observation(read, pid, cmd, k, batch, n)
            reps = max(2, min(200_000, round(REUSE_NS / c)))
            steady = observation(read, pid, cmd, k, reps, n)
            noise = [
                observation(read, pid, cmd, "noop", 0, n * batch) for _ in range(5)
            ]
            ipc = {field: median(v[field] for v in noise) for field in energy.FIELDS}
            np.testing.assert_array_equal(cmd(k, 0), answers[k], err_msg=k)
            results[k] = {
                "first": a,
                "second_ns": b / n,
                "third_ns": c / n,
                "setup_ns": setup,
                "pressure": disturbed,
                "reuse": steady,
                "ipc": ipc,
            }
    return {"results": results, "n": len(answers["y"])}


def signature(dev, i, g, index, binary):
    paths = inputs(g) if dev else [input_file(g)]
    start = (index + PILOT.index(i)) % len(METHODS)
    order = list(METHODS[start:] + METHODS[:start])
    return {
        "profile": i,
        "group": g,
        "index": index,
        "model": model(i),
        "order": order,
        "reference": PIN,
        "binary": binary,
        "inputs": [digest(p) for p in paths],
        "packs": digest(HERE / "compact_packs.json"),
        "pressure_mib": PRESSURE,
        "development": dev,
    }


def measure(dev=False):
    verify()
    read = meter()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    binary = digest(EXE)
    pairs = (
        [(0, "short_mixed"), (0, "short_clinc"), (11, "short_prompts")]
        if dev
        else [(i, g) for g in GROUPS for i in PILOT]
    )
    root = RUNS / ("development" if dev else "fresh")
    for idx in range(3 if dev else TRIALS):
        offset = (5 * idx) % len(pairs)
        for i, g in pairs[offset:] + pairs[:offset]:
            job = signature(dev, i, g, idx, binary)
            file = root / f"{i}-{g}-{idx}.json"
            if file.exists():
                assert json.loads(file.read_bytes())["job"] == job
                continue
            paths = inputs(g) if dev else [input_file(g)]
            answers = reference(dev, g, i)
            measured = gate.run(
                lambda paths=paths, i=i, job=job, answers=answers: once(
                    paths, i, job["order"], answers, read
                )
            )
            json_out(file, dict(job=job, **measured))
            print(
                "accepted",
                g,
                i,
                idx,
                *(round(measured["results"][k]["first"]["ns"], 1) for k in METHODS),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("development", "fresh"))
    if not __debug__:
        raise RuntimeError("Use checks")
    measure(p.parse_args().phase == "development")
