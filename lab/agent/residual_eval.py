"""Verify independent turn labels, Rust score arithmetic and split invariance."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import agent_counts as ac
import energy
import numpy as np
import residual_check
import residual_worker as rust
import residuals
import risk
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from fragments import split
from labels import model
from residual_cases import THIRD as cases
from traces import HERE, ISSUES, REPORT, STEPS
from truth import MODELS, table

WHOLE = ("regular", "hf", "pair", "bytes4")
UPDATES = ("stream", "rolling", "legacy", "hf_add", "bytes_add", *rust.VARIANTS)
METHODS = (*WHOLE, *UPDATES, "auto", "scan")


def paths(i, k, timed=False):
    return [cases.paths(i, timed)] + ([table(i)] if k.startswith("hf") else [])


def worker(i, k, timed=False):
    if k in rust.VARIANTS:
        return rust.worker(i, k, cases.paths(i, timed))
    return energy.worker(str(rust.EXE), paths(i, k, timed), k + ":" + model(i))


def definition(i):
    return {
        "profile": i,
        "model": model(i),
        "reference": PIN,
        "binary": digest(rust.EXE),
        "worker_lock": digest(HERE / "Cargo.lock"),
        "selection": digest(HERE / "RESIDUAL.md"),
        "pack": ac.pack(i),
        "variants": residual_check.verify(i),
        "truth": cases.metadata(i),
    }


PANEL = ac.Panel(
    cases.root,
    REPORT / "residual",
    rust.EXE,
    paths,
    worker,
    definition,
    cases.verify,
    cases.episodes,
    METHODS,
    WHOLE,
)


def check(i, data, geometry, score):
    if score:
        ac.label(i, PANEL)
    values = ac.read(i, PANEL)
    assert values["hf_id_match"].all()
    y = values["truth"]
    n = 64
    file = cases.root / f"fragmented-{i}.json"
    replays = [[x[0], *[p for s in x[1:] for p in split(s, n)]] for x in data]
    json_out(file, [[x, int(v)] for x, v in zip(replays, y[:, 0], strict=True)])
    rows = []
    for k, expected in residuals.growth(i, geometry, y, residual_check.scores):
        np.testing.assert_array_equal(expected, values[k], err_msg=k)
        context = (
            energy.worker(str(rust.EXE), [file], "rolling:" + model(i))
            if k == "rolling"
            else rust.worker(i, k, file)
        )
        with context as (_, size, cmd):
            assert size == ISSUES
            assert cmd("seed", 1) > 0 and cmd("advance", 1) > 0
            raw = np.array(cmd("values", 0), dtype=np.int64).reshape(
                1 + n * STEPS, size
            )
        observed = raw[::n].T
        np.testing.assert_array_equal(observed, expected, err_msg=k)
        rows.append(
            {
                "profile": i,
                "method": k,
                "writes_per_turn": n,
                "boundaries": int(expected.size),
                "different": int((observed != expected).sum()),
            }
        )
    print(
        model(i), "all seven methods match before and after fragmentation", flush=True
    )
    return rows


def run(jobs, score):
    verify_export()
    data = cases.episodes()
    geometry = residuals.points(data, updates=True)
    fn = partial(check, data=data, geometry=geometry, score=score)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = [row for profile in pool.map(fn, MODELS) for row in profile]
    ac.report(PANEL)
    risk.report(PANEL)
    csv_out("fragments.csv", rows, PANEL.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    run(args.jobs, args.op == "score")
