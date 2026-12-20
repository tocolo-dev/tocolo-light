"""Validate the proposed Rust implementations before opening the second panel."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import agent_counts as ac
import confirm_build as cb
import confirm_inputs as inputs
import confirm_truth as labels
import energy
import fragments
import grid
import numpy as np
import risk
from build import PIN, digest, verify_export
from labels import model
from prefix import adjust
from traces import HERE, REPORT
from truth import MODELS, table


def paths(i, k, timed=False):
    return [labels.input_file(i, timed)] + ([table(i)] if k.startswith("hf") else [])


def worker(i, k, timed=False):
    return energy.worker(str(cb.EXE), paths(i, k, timed), k + ":" + model(i))


def definition(i):
    return {
        "profile": i,
        "model": model(i),
        "reference": PIN,
        "pack": ac.pack(i),
        "binary": digest(cb.EXE),
        "worker_lock": digest(HERE / "Cargo.lock"),
        "episodes": digest(inputs.MANIFEST),
        "truth": labels.metadata(i),
        "selection": digest(HERE / "CONFIRM.md"),
    }


WHOLE = ("regular", "hf", "sampled", "pair", "half", *cb.WHOLE, "bytes4")
UPDATE = (
    "regular",
    "stream",
    "hf_add",
    "rolling",
    "auto",
    "legacy",
    "pair_add",
    *cb.UPDATES,
    "bytes_add",
)
METHODS = tuple(dict.fromkeys((*WHOLE, *UPDATE, "exact_add", "scan", "both", "chars4")))
NEXT = ac.Panel(
    labels.ROOT,
    REPORT / "confirmation",
    cb.EXE,
    paths,
    worker,
    definition,
    labels.verify,
    inputs.episodes,
    METHODS,
    WHOLE,
)


def check(i, geo, first):
    values = ac.read(i) if first else ac.read(i, NEXT)
    y = values["truth"]
    assert values["hf_id_match"].all()
    if first:
        for name in ("rolling", "pair", "scan"):
            check = ac.predictions(
                i, name, ac.Panel(worker=partial(ac.worker, exe=cb.EXE))
            )
            np.testing.assert_array_equal(values[name], check)

        def actual(k):
            return ac.predictions(
                i, k, ac.Panel(worker=partial(ac.worker, exe=cb.EXE), whole=WHOLE)
            )
    else:

        def actual(k):
            return values[k]

    for op, methods in (("whole", cb.WHOLE), ("advance", cb.UPDATES)):
        plan = grid.prepare(i, geo[op])
        for k, (cap, width) in methods.items():
            observed = actual(k)
            raw = grid.predict(plan, y, op, cap or None, width, "golden")
            if op == "whole":
                np.testing.assert_array_equal(observed[:, -1], raw, err_msg=k)
            else:
                np.testing.assert_array_equal(observed[:, 0], y[:, 0])
                guess = adjust(raw, y[:, 0, None], values["pair"][:, 0, None], 2)
                np.testing.assert_array_equal(observed[:, 1:], guess, err_msg=k)
    print("checked all new kernels", model(i), flush=True)


def parity(first, jobs):
    data = ac.FIRST.episodes() if first else NEXT.episodes()
    geo = {op: grid.points(data, op) for op in ("whole", "advance")}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(partial(check, geo=geo, first=first), MODELS))


def report():
    ac.report(NEXT)
    risk.report(NEXT)
    fragments.report(NEXT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("check", "score", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    verify_export()
    if args.op == "check":
        parity(True, args.jobs)
    else:
        if args.op == "score":
            parity(True, args.jobs)
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(partial(ac.label, panel=NEXT), MODELS))
        parity(False, args.jobs)
        report()
