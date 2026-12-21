"""Measure repeat calibration and separate full-scan bias from sampling error."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import packet
import packet_eval
import recheck_cases
import recheck_truth
import sampling_probe as probe
import structure_fit as fit
import web_screen
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import REPORT

WORK = fit.WORK / "scores"
OUTPUT = REPORT / "structure"
METHODS = ("scan", *packet.METHODS[2:])
VALID = "validation"
KEYS = (*probe.KEYS, *((VALID, f) for f in recheck_cases.FORMATS))
GROUPS = {**web_screen.COLLECTIONS, VALID: (VALID,)}


def sources(p, f):
    if p == VALID:
        return recheck_truth.folder(p, f) / "text.bin"
    return probe.path(p, f)


def reference(p, f):
    if p == VALID:
        return recheck_truth.counts(p, f)
    return probe.targets(p, f)


def scores(k, p, f):
    return WORK / f"{k}-{p}-{f}.npy"


def calculate(i, k, paths, n):
    ref = subprocess.check_output([packet.SCALAR, fit.pack(k, i), *paths])
    return np.frombuffer(ref, dtype="<i8").reshape(n, len(METHODS))


def evaluate(jobs):
    WORK.mkdir(parents=True, exist_ok=True)
    assert read(packet.CHECK) == packet.signature()
    assert read(fit.PINS) == fit.meta()
    earlier = packet_eval.predictions(VALID)
    paths = [sources(p, f) for p, f in KEYS]
    for f in recheck_cases.FORMATS:
        assert (
            digest(sources(VALID, f))
            == read(recheck_truth.BASE / VALID / "reference.json")["data"][f][
                "text.bin"
            ]
        )
    sizes = [reference(p, f).shape[1] for p, f in KEYS]
    starts = np.cumsum([0, *sizes])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k in fit.KEYS:
            pred = np.stack(
                list(
                    pool.map(partial(calculate, k=k, paths=paths, n=sum(sizes)), EXACT)
                )
            )
            for j, (p, f) in enumerate(KEYS):
                x = pred[:, starts[j] : starts[j + 1]]
                if k == fit.KEYS[0]:
                    if p == VALID:
                        z = recheck_cases.FORMATS.index(f)
                        for name in METHODS:
                            if name in earlier:
                                np.testing.assert_array_equal(
                                    x[:, :, METHODS.index(name)], earlier[name][z]
                                )
                    else:
                        np.testing.assert_array_equal(
                            x[:, :, 1:], np.load(packet.WORK / f"{p}-{f}.npy")
                        )
                np.save(scores(k, p, f), x)
            print(k, pred.size, "scores", flush=True)
    pin(WORK / "outputs.json", signature())


def signature():
    return {
        "tables": digest(fit.PINS),
        "scalar": digest(packet.SCALAR),
        "validation": digest(recheck_truth.BASE / VALID / "reference.json"),
        "previous": digest(packet.CHECK),
        "methods": list(METHODS),
        "scores": {
            scores(k, p, f).name: digest(scores(k, p, f))
            for k in fit.KEYS
            for p, f in KEYS
        },
    }


def report():
    assert read(WORK / "outputs.json") == signature()
    rows = []
    for g, panels in GROUPS.items():
        keys = [(p, f) for p, f in KEYS if p in panels]
        y = np.concatenate([reference(p, f) for p, f in keys], axis=1)
        for k in fit.KEYS:
            x = np.concatenate([np.load(scores(k, p, f)) for p, f in keys], axis=1)
            for j, method in enumerate(METHODS):
                rows.append(
                    {
                        "group": g,
                        "fit": k,
                        "layout": method,
                        **web_screen.moments(y, x[:, :, j]),
                    }
                )
    csv_out("accuracy.csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        evaluate(args.jobs)
    report()
