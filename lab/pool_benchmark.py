"""Measure exact splits, persistent pool overhead and already-available batches."""

import argparse
import json
import random
import subprocess

from boundary_labels import OUT
from boundary_report import export, validate
from energy import (
    BASE,
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
)
from energy_report import timing
from panel_benchmark import path as panel_path
from panel_benchmark import paths
from profiles import ROOT
from v2_benchmark import native

NATIVE = OUT / "pool-native"
DIR = OUT / "pool"
REPORT = ROOT / "docs/pools.json"
SIZES = {"panel": (1, 32, 128, 512, 2048, 8192), "128000": (1, 4, 8, 40)}
LANES = (2, 4, 8)
METHODS = ("direct", "corrected")


def build():
    light = private_crate(NATIVE, boundary=True)
    folder = light / "src/v2"
    put(folder / "boundary/partitions.rs", (ROOT / "lab/partitions.rs").read_bytes())
    mod = folder / "boundary.rs"
    put(mod, mod.read_bytes() + b"\nmod partitions;\n")
    return native(
        False,
        folder=NATIVE,
        light=light,
        source="pool_bench.rs",
        reference=False,
        pool=True,
    )


def prepare(group):
    raw = [s for path in paths(group) for s in json.loads(path.read_bytes())]
    order = list(range(len(raw)))
    random.Random(61023).shuffle(order)
    order = order[: max(SIZES[group])]
    assert len(order) == max(SIZES[group])
    put(
        DIR / f"{group}.json",
        json.dumps([raw[i] for i in order], ensure_ascii=False).encode(),
    )
    prior = json.loads(panel_path(group, 0, 0).read_bytes())["counts"]
    return {k: [prior[k][i] for i in order] for k in ("regular", *METHODS)}


def jobs():
    for group, sizes in SIZES.items():
        for size in sizes:
            for method in METHODS:
                for lanes in LANES:
                    yield group, size, method, lanes, "outside"
                # Give the pool its best case. The calling thread is already
                # participating, so there is no per-batch dispatch into it.
                yield group, size, method, 4, "inside"


def spec(size, method, lanes, caller):
    return f"{method}:{size}:{lanes}:{caller}"


def result_path(index, group, size, method, lanes, caller):
    return DIR / f"{group}-{method}-{size}-{lanes}-{caller}-{index}.json"


def operations(size):
    return ("serial", "parallel", "dispatch") if size == 1 else ("serial", "parallel")


def weights():
    return {k: digest(OUT / f"{k}8-o200k.bin") for k in METHODS}


def measure(exe, resume):
    for group in SIZES:
        prepare(group)
    w = weights()
    sample = meter()
    for index in range(PROCESSES):
        plan = list(jobs())
        random.Random(4078 + index).shuffle(plan)
        for job in plan:
            group, size, method, lanes, caller = job
            path = result_path(index, *job)
            if resume and path.exists():
                continue
            key = spec(size, method, lanes, caller)
            print(key, flush=True)
            row = observe(
                group,
                str(exe),
                index,
                sample,
                ROUNDS,
                MILLIS,
                [DIR / f"{group}.json"],
                operations(size),
                key,
            )
            row["tables"] = w
            put(path, json.dumps(row).encode())
    assert weights() == w


def summarize(job, expected, w, files):
    group, size, method, lanes, caller = job
    runs = []
    pred = expected[method]
    sums = [sum(pred[i : i + size]) for i in range(0, len(pred), size)]
    for index in range(PROCESSES):
        row = json.loads(result_path(index, *job).read_bytes())
        validate(
            row,
            group,
            spec(size, method, lanes, caller),
            index,
            files,
            w,
            operations(size),
        )
        assert all(v == sums for v in row["counts"].values())
        runs.append(row)
    out = {}
    for op in operations(size):
        item = timing(runs, op, len(pred), sum(expected["regular"]))
        out[op] = {k: item[k] for k in ("ns", "uJ", "cores")}
        out[op]["batch_us"] = round(item["ns"] * size / 1000, 5)
    out["speedup"] = round(out["serial"]["ns"] / out["parallel"]["ns"], 3)
    out["energy_ratio"] = round(out["parallel"]["uJ"] / out["serial"]["uJ"], 3)
    return out


def report(check):
    expected = {g: prepare(g) for g in SIZES}
    files = {g: {f"{g}.json": digest(DIR / f"{g}.json")} for g in SIZES}
    w = weights()
    groups = {k: {} for k in SIZES}
    for job in jobs():
        g, size, method, lanes, caller = job
        groups[g].setdefault(method, {}).setdefault(str(size), {})[
            f"{caller}_{lanes}"
        ] = summarize(job, expected[g], w, files[g])
    export(
        REPORT,
        {
            "reference": BASE,
            "processes": PROCESSES,
            "rounds": ROUNDS,
            "target_ms": MILLIS,
            "input_sha256": files,
            "table_sha256": w,
            "groups": groups,
        },
        check,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("test", "measure", "resume", "report")
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for action in args.actions:
        if action == "test":
            build()
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--offline",
                    "--release",
                    "--lib",
                    "-p",
                    "tocolo-light",
                ],
                cwd=NATIVE,
                check=True,
            )
        elif action == "report":
            report(args.check)
        else:
            measure(build(), action == "resume")
