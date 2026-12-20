"""Screen multilingual training on six prior panels and archived long documents."""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor

import adapt_budget as budget
import adapt_domains as domains
import adapt_eval
import adapt_inputs as inputs
import adapt_screen
import adapt_worker as rust
import agent_counts as ac
import energy
import language_fit as fit
import numpy as np
from build import digest, put, verify_export
from cache_lab import csv_out
from labels import model
from traces import REPORT
from truth import MODELS

ROOT = fit.ROOT / "tables"
CANDIDATES = ("standard", "balanced", *fit.VARIANTS)


def table(k, i):
    return ROOT / f"{k}-{i}.tlp" if k in fit.VARIANTS else budget.path(k, i)


def export():
    fit.check()
    assert inputs.read(budget.SELECTED) == budget.metadata()
    for i, k in itertools.product(MODELS, fit.VARIANTS):
        raw = budget.path("standard", i).read_bytes()[:8] + fit.table(k, i)
        assert len(raw) == 131080
        put(table(k, i), raw)


def run(i, k, file, operation, pack=table):
    method = "rolling" if operation == "advance" else "pair"
    with energy.worker(str(rust.EXE), [file, pack(k, i)], method + ":" + model(i)) as (
        _,
        n,
        cmd,
    ):
        if operation == "advance":
            assert cmd("seed", 1) > 0 and cmd(operation, 1) > 0
            return np.asarray(cmd("values", 0)).reshape(-1, n).T
        assert cmd(operation, 1) > 0
        return np.asarray(cmd("values", 0)[:n])


def stats(panel, i, k, metric, target, values):
    return adapt_screen.measured(
        {"panel": panel, "profile": i, "metric": metric}, k, target, values
    )


def coding(panel, i, k, source, check, pack=table):
    file = source.paths(i, "rolling")[0]
    values = check[i]
    y = values["truth"]
    add = run(i, k, file, "advance", pack)
    end = run(i, k, file, "whole", pack)
    assert (add[:, 0] == y[:, 0]).all()
    if k == "standard":
        np.testing.assert_array_equal(add, values["rolling"])
        np.testing.assert_array_equal(end, values["pair"][:, -1])
    if k == "balanced" and "fit_roll" in values:
        np.testing.assert_array_equal(add, values["fit_roll"])
        np.testing.assert_array_equal(end, values["fit_pair"][:, -1])
    if k == "exact-all-4" and "mixed_roll" in values:
        np.testing.assert_array_equal(add, values["mixed_roll"])
        np.testing.assert_array_equal(end, values["mixed_pair"][:, -1])
    return [
        stats(panel, i, k, "delta", np.diff(y), np.diff(add)),
        stats(panel, i, k, "end", y[:, -1], end),
    ]


def ordinary(panel, i, k, file, check, pack=table):
    y = check[i]
    end = run(i, k, file, "whole", pack)
    if k == "exact-all-4" and "mixed_pair" in y:
        np.testing.assert_array_equal(end, y["mixed_pair"])
    if k in ("standard", "balanced"):
        np.testing.assert_array_equal(end, y["pair" if k == "standard" else "fit_pair"])
    return stats(panel, i, k, "other", y["regular"], end)


def compare(jobs):
    verify_export()
    rust.check()
    export()
    keys = list(itertools.product(MODELS, CANDIDATES))
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        panels = {
            **adapt_screen.DEV,
            **{f"updates{n}": adapt_eval.panel(n) for n in inputs.HORIZONS},
        }
        for name, panel in panels.items():
            labels = {i: ac.read(i, panel) for i in MODELS}

            def episode(key, name=name, panel=panel, labels=labels):
                return coding(name, *key, panel, labels)

            for records in pool.map(episode, keys):
                rows.extend(records)
            print("verified", name, flush=True)
        info = inputs.read(domains.MANIFEST)
        for name in domains.SUITES:
            path = domains.OUT / (name + ".json")
            assert digest(path) == info["suites"][name]["text"]
            labels = {}
            for i in MODELS:
                check = inputs.read(domains.OUT / f"{name}-{i}.json")
                assert check["meta"]["worker"] == digest(rust.EXE)
                labels[i] = {k: np.asarray(v) for k, v in check["counts"].items()}

            def transfer(key, name=name, path=path, labels=labels):
                return ordinary(name, *key, path, labels)

            rows.extend(pool.map(transfer, keys))
            print("verified", name, flush=True)
    csv_out("language_screen.csv", rows, REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    compare(args.jobs)
