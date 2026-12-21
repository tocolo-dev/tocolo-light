"""Measure repeat calibration and separate full-scan bias from sampling error."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import packet
import packet_eval
import passage_fit
import recheck_cases
import recheck_truth
import sampling_probe as probe
import structure_fit
import variance_fit
import web_screen
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import REPORT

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


def scores(fit, k, p, f):
    return fit.WORK / "scores" / f"{k}-{p}-{f}.npy"


def calculate(i, fit, k, paths, n):
    ref = subprocess.check_output([packet.SCALAR, fit.pack(k, i), *paths])
    return np.frombuffer(ref, dtype="<i8").reshape(n, len(METHODS))


def evaluate(fit, jobs):
    work = fit.WORK / "scores"
    work.mkdir(parents=True, exist_ok=True)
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
                    pool.map(
                        partial(calculate, fit=fit, k=k, paths=paths, n=sum(sizes)),
                        EXACT,
                    )
                )
            )
            for j, (p, f) in enumerate(KEYS):
                x = pred[:, starts[j] : starts[j + 1]]
                if fit is passage_fit and k.endswith("p00"):
                    expected = "tiles" + k[1:-3]
                    np.testing.assert_array_equal(
                        x, np.load(scores(structure_fit, expected, p, f))
                    )
                if fit is variance_fit and k == "var0":
                    np.testing.assert_array_equal(
                        x, np.load(scores(passage_fit, variance_fit.choice(), p, f))
                    )
                if fit is structure_fit and k == fit.KEYS[0]:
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
                np.save(scores(fit, k, p, f), x)
            print(k, pred.size, "scores", flush=True)
    pin(work / "outputs.json", signature(fit))


def signature(fit):
    return {
        "tables": digest(fit.PINS),
        "scalar": digest(packet.SCALAR),
        "validation": digest(recheck_truth.BASE / VALID / "reference.json"),
        "previous": digest(packet.CHECK),
        "methods": list(METHODS),
        "scores": {
            scores(fit, k, p, f).name: digest(scores(fit, k, p, f))
            for k in fit.KEYS
            for p, f in KEYS
        },
    }


def report(fit):
    assert read(fit.WORK / "scores/outputs.json") == signature(fit)
    rows = []
    for g, panels in GROUPS.items():
        keys = [(p, f) for p, f in KEYS if p in panels]
        y = np.concatenate([reference(p, f) for p, f in keys], axis=1)
        for k in fit.KEYS:
            x = np.concatenate([np.load(scores(fit, k, p, f)) for p, f in keys], axis=1)
            for j, method in enumerate(METHODS):
                extra = {}
                if fit is variance_fit:
                    diff = abs(x[:, :, j] - x[:, :, 0])
                    extra = {
                        "diff_vs_scan": round(100 * diff.sum() / y.sum(), 6),
                        "max_vs_scan": int(diff.max()),
                    }
                rows.append(
                    {
                        "group": g,
                        "fit": k,
                        "layout": method,
                        **web_screen.moments(y, x[:, :, j]),
                        **extra,
                    }
                )
    csv_out("accuracy.csv", rows, REPORT / fit.WORK.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--passages", action="store_true")
    group.add_argument("--variance", action="store_true")
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    experiment = passage_fit if args.passages else structure_fit
    if args.variance:
        experiment = variance_fit
    if args.op == "run":
        evaluate(experiment, args.jobs)
    report(experiment)
