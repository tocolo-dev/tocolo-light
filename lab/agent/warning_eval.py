"""Prospective replay of repetition warnings for complete tool responses."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import agent_counts as ac
import energy
import numpy as np
import repetition
import residuals
import risk
import warning_build as native
from build import PIN, digest, verify_export
from cache_lab import csv_out
from labels import model
from residual_cases import FOURTH as cases
from traces import HERE, ISSUES, REPORT, STEPS
from truth import MODELS, table

UPDATES = (
    "stream",
    "rolling",
    "warn",
    "replace",
    "restart",
    "length",
    "auto",
    "auto_restart",
    "bytes_add",
    "hf_add",
    "legacy",
)
WHOLE = ("regular", "hf", "pair", "bytes4")
METHODS = (*WHOLE, *UPDATES, "exact_add", "scan")


def paths(i, k, timed=False):
    return [cases.paths(i, timed)] + ([table(i)] if k.startswith("hf") else [])


def worker(i, k, timed=False):
    return energy.worker(str(native.EXE), paths(i, k, timed), k + ":" + model(i))


def definition(i):
    return {
        "profile": i,
        "model": model(i),
        "reference": PIN,
        "binary": digest(native.EXE),
        "worker_lock": digest(HERE / "Cargo.lock"),
        "selection": digest(HERE / "WARNING.md"),
        "kernel": digest(HERE / "warning.rs"),
        "pack": ac.pack(i),
        "truth": cases.metadata(i),
    }


PANEL = ac.Panel(
    cases.root,
    REPORT / "repetition",
    native.EXE,
    paths,
    worker,
    definition,
    cases.verify,
    cases.episodes,
    METHODS,
    WHOLE,
)


def verify_policy(values, delta, flags, rule):
    y = values["truth"]
    start = values["auto"][:, 0] if rule == "auto_restart" else y[:, 0]
    units = start * 256
    expected = [start]
    added = np.diff(values["exact_add"])
    for j in range(STEPS):
        if rule in ("restart", "auto_restart"):
            replacement = y[:, j + 1]
        else:
            replacement = expected[-1] + added[:, j]
        units = np.where(flags[:, j], replacement * 256, units + delta[:, j])
        expected.append((units + 128) // 256)
    np.testing.assert_array_equal(
        np.stack(expected, axis=1), values[rule], err_msg=rule
    )


def check(i, score, geo, indicator, sizes):
    if score:
        ac.label(i, PANEL)
    results = ac.read(i, PANEL)
    assert results["hf_id_match"].all()
    with worker(i, "signal") as (_, n, cmd):
        assert n == ISSUES and cmd("seed", 1) > 0 and cmd("advance", 1) > 0
        flags = np.array(cmd("values", 0)).reshape(1 + STEPS, n).T
    assert (flags[:, 0] == 0).all()
    np.testing.assert_array_equal(flags[:, 1:], indicator)
    _, raw = next(residuals.units(i, geo, updates=True, rules={"all": (1, 4, 0)}))
    delta = raw.reshape(-1, STEPS)
    np.testing.assert_array_equal(results["warn"], results["rolling"])
    for policy in ("replace", "restart", "length", "auto_restart"):
        watch = sizes >= 16384 if policy == "length" else indicator
        verify_policy(results, delta, watch, policy)
    print(model(i), "flag and policy checks passed", flush=True)
    return results


def summary(results, flags, sizes, requests):
    y = np.stack([r["truth"] for r in results])
    p = np.stack([r["rolling"] for r in results])
    miss = np.diff(y) - np.diff(p)
    big = miss >= 512
    severe = big & (10 * miss > np.diff(y))
    row = {
        "turns": flags.size,
        "flagged": int(flags.sum()),
        "issues_flagged": int(flags.any(axis=1).sum()),
        "bytes": int(sizes.sum()),
        "flagged_bytes": int(sizes[flags].sum()),
        "request_bytes_flagged": int(requests[flags].sum()),
        "scenarios": int(miss.size),
        "large": int(big.sum()),
        "large_caught": int((big & flags).sum()),
        "severe": int(severe.sum()),
        "severe_caught": int((severe & flags).sum()),
        "severe_issues": int(severe.any(axis=(0, 2)).sum()),
        "min_overlooked": int(np.where(flags, 0, miss).min()),
        "max_overlooked": int(np.where(flags, 0, miss).max()),
    }
    return row


def run(score, jobs):
    verify_export()
    data = cases.episodes()
    geo = residuals.points(data, updates=True)
    lengths = np.array([[len(s.encode()) for s in row] for row in data])
    sizes = lengths[:, 1:]
    requests = lengths.cumsum(axis=1)[:, 1:]
    watches = repetition.masks(data)
    indicator = watches["spread16384_170"]
    one = partial(check, score=score, geo=geo, indicator=indicator, sizes=sizes)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = dict(zip(MODELS, pool.map(one, MODELS), strict=True))
    assert cases.metadata(10)["reference"] == cases.metadata(11)["reference"]
    report = []
    for k in ("never", "spread16384_170", "bytes_16384"):
        rows = {str(i): [values] for i, values in results.items()}
        rows["pooled"] = [results[i] for i in repetition.PROFILES]
        for profile, values in rows.items():
            report.append(
                {
                    "rule": k,
                    "profile": profile,
                    **summary(values, watches[k], sizes, requests),
                }
            )
    ac.report(PANEL)
    risk.report(PANEL)
    csv_out("warnings.csv", report, PANEL.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    run(args.op == "score", args.jobs)
