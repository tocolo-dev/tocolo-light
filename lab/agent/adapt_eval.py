"""Prospective score and exactness checks on held-out coding sessions."""

import argparse
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import adapt_budget as budget
import adapt_inputs as inputs
import adapt_truth as ref
import adapt_worker as rust
import agent_counts as ac
import fragments
import grid
import intervals
import numpy as np
import risk
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import model
from traces import HERE, ISSUES, REPORT, TIMED
from truth import MODELS


def panel(n):
    root = ref.root(n)

    def paths(i, k, timed=False):
        return rust.paths(i, k, ref.cases(n, i, timed))

    def worker(i, k, timed=False):
        return rust.worker(i, k, ref.cases(n, i, timed))

    def fingerprint(i):
        return {
            "profile": i,
            "model": model(i),
            "reference": PIN,
            "binary": digest(rust.EXE),
            "worker_lock": digest(HERE / "Cargo.lock"),
            "truth": ref.metadata(n, i),
            "profiles": {key: digest(budget.path(key, i)) for key in budget.PACKS},
        }

    return ac.Panel(
        root,
        REPORT / f"adapt{n}",
        rust.EXE,
        paths,
        worker,
        fingerprint,
        partial(ref.verify, n),
        partial(inputs.episodes, n),
        rust.METHODS,
        rust.WHOLE,
        n,
        rust.SEEDED,
    )


@dataclass(frozen=True)
class Coverage:
    tables: tuple = (
        ("standard", "rolling", "auto", "scan", "pair"),
        ("balanced", "fit_roll", "fit_auto", "fit_scan", "fit_pair"),
        ("agent", "agent_roll", None, None, None),
        ("blend", "blend_roll", None, None, None),
    )
    selected: str = "balanced"
    path: Callable = budget.path
    worker: Callable = rust.worker

    def streams(self):
        return next(row[1:4] for row in self.tables if row[0] == self.selected)


def split(source, i, pieces, values, coverage):
    y = values["truth"]
    f = source.root / f"fragmented-{i}.json"
    json_out(f, [[x, int(v)] for x, v in zip(pieces, y[:, 0], strict=True)])
    rows = []
    for k in coverage.streams():
        with coverage.worker(i, k, f) as (_, m, cmd):
            assert m == ISSUES and cmd("seed", 1) > 0 and cmd("advance", 1) > 0
            x = np.array(cmd("values", 0)).reshape(source.steps * 64 + 1, m)
        pred = x[::64].T
        np.testing.assert_array_equal(pred, values[k])
        rows.append(
            {
                "profile": i,
                "method": k,
                "writes_per_turn": 64,
                "writes": m * source.steps * 64,
                "boundaries": pred.size,
                "different": int((pred != values[k]).sum()),
            }
        )
    return rows


def integers(i, values, geo, coverage):
    """No Rust LUT calls. Reconstruct samples and raw integer sums independently."""
    y = values["truth"]
    for name, key, auto, scan, pair in coverage.tables:

        def plan(op, name=name):
            return grid.prepare(i, geo[op], coverage.path(name, i))

        advance = plan("advance")
        rolling = budget.predict(advance, y, "advance")
        np.testing.assert_array_equal(rolling, values[key], err_msg=key)
        if not auto:
            continue
        whole = plan("whole")
        seed = plan("seed")

        def current(p):
            return budget.predict(p, y, "whole", budget.variable(p[0]), 32, "strata")

        np.testing.assert_array_equal(current(whole), values[pair][:, -1])
        np.testing.assert_array_equal(current(seed), values[pair][:, 0])
        np.testing.assert_array_equal(
            rolling + (current(seed) - y[:, 0])[:, None], values[auto]
        )
        units = np.c_[grid.units(seed), grid.units(advance).reshape(len(y), -1)]
        np.testing.assert_array_equal((units.cumsum(axis=1) + 32) // 64, values[scan])
        np.testing.assert_array_equal(
            budget.predict(whole, y, "whole"), values[scan][:, -1]
        )
        if name == coverage.selected:
            for k, (cap, width) in rust.CAPPED.items():
                np.testing.assert_array_equal(
                    budget.predict(advance, y, "advance", cap, width),
                    values[k],
                    err_msg=k,
                )
            for k, (cap, width) in rust.FIXED.items():
                np.testing.assert_array_equal(
                    budget.predict(whole, y, "whole", cap, width),
                    values[k][:, -1],
                    err_msg=k,
                )
                np.testing.assert_array_equal(
                    budget.predict(seed, y, "seed", cap, width),
                    values[k][:, 0],
                    err_msg=k,
                )


def drift(i, values, n, methods):
    y = values["truth"]
    for end in range(8, n + 1, 8):
        for k in methods:
            x = values[k]
            for metric, actual, estimate in [
                ("end", y[:, end], x[:, end]),
                ("net", y[:, end] - y[:, 0], x[:, end] - x[:, 0]),
                ("delta", np.diff(y[:, : end + 1]), np.diff(x[:, : end + 1])),
            ]:
                err = estimate - actual
                yield {
                    "profile": i,
                    "method": k,
                    "turn": end,
                    "metric": metric,
                    "median_abs": float(np.median(abs(err))),
                    "mean_error": round(float(err.mean()), 6),
                    "abs_error": int(abs(err).sum()),
                    "signed_error": int(err.sum()),
                    **ac.stats(actual, estimate),
                }


def report(source, jobs, coverage=Coverage()):
    data = source.episodes()
    geo = {op: grid.points(data, op) for op in ("advance", "whole", "seed")}
    pieces = [
        [x[0], *[p for turn in x[1:] for p in fragments.split(turn, 64)]] for x in data
    ]

    def check(i):
        source.verify(i)
        values = ac.read(i, source)
        assert values["hf_id_match"].all()
        np.testing.assert_array_equal(values["truth"], values["hf"])
        np.testing.assert_array_equal(values["exact_add"], values["hf_add"])
        integers(i, values, geo, coverage)
        rows = split(source, i, pieces, values, coverage)
        print("arithmetic and split checks passed", source.steps, i, flush=True)
        return values, rows

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        checked = dict(zip(MODELS, pool.map(check, MODELS), strict=True))
    samples = {i: v[0] for i, v in checked.items()}
    assert (
        source.definition(10)["truth"]["reference"]
        == source.definition(11)["truth"]["reference"]
    )
    rows = []
    for profile in ("pooled", *MODELS):
        rows.extend(
            intervals.evaluate(
                source.output.name,
                [samples],
                source.methods,
                {
                    "delta": "rolling",
                    "total": "rolling",
                    "end": "pair",
                    "net": "rolling",
                },
                profile=profile,
            )
        )
    outputs = {
        "intervals": [*rows],
        "fragments": [x for _, part in checked.values() for x in part],
        "drift": [
            x
            for i, val in samples.items()
            for x in drift(i, val, source.steps, source.methods)
        ],
    }
    if source.steps == 32:
        outputs["timed_errors"] = [
            {"profile": i, "method": k, "metric": metric, **ac.stats(a, b)}
            for i, val in samples.items()
            for k in source.methods
            for metric, (a, b) in ac.comparison(
                val["truth"][:TIMED], val[k][:TIMED]
            ).items()
        ]
    for key, rows in outputs.items():
        csv_out(key + ".csv", rows, source.output)
    ac.report(source)
    risk.report(source)


def run(n, jobs, score=False):
    verify_export()
    assert budget.metadata() == inputs.read(budget.SELECTED)
    rust.check()
    source = panel(n)
    if score:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(partial(ac.label, panel=source), MODELS))
    report(source, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("score", "report"))
    parser.add_argument("--steps", type=int, choices=inputs.HORIZONS)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    for n in (args.steps,) if args.steps else inputs.HORIZONS:
        run(n, args.jobs, args.op == "score")
