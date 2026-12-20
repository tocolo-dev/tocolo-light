"""Evaluate two fixed tables per reference on a held-out search workload."""

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import adapt_worker
import agent_counts as ac
import family_eval
import family_fit
import numpy as np
import risk
import search_cases as cases
import search_truth as reference
import truth
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import EXACT, model
from residual_cases import pin
from traces import HERE, ISSUES, REPORT

OUTPUT = REPORT / "search"
PINS = HERE / "search_predictions.json"
MODES = {
    **family_eval.AGENTS,
    "sampled": "sampled",
    "dual_auto": "auto",
    "dual_scan": "scan",
    "legacy": "legacy",
}
BUDGETS = {
    "append": ("dual_roll", "dual_auto", "dual_scan", "rolling", "bytes_add", "stream"),
    "whole": ("dual_pair", "pair", "sampled", "bytes4", "regular"),
}


def path(key, i):
    return cases.BASE / key / f"predictions-{i}.json"


def definition():
    return {
        "reference": digest(reference.PINS),
        "pack": digest(family_fit.PINS),
        "reference_revision": PIN,
        "worker": digest(adapt_worker.EXE),
        "modes": MODES,
    }


def pins():
    return {
        **definition(),
        "output": {
            k: {str(i): digest(path(k, i)) for i in EXACT} for k in cases.FORMATS
        },
    }


def score(i, key, episodes):
    y = reference.targets(key, i)
    with tempfile.TemporaryDirectory(dir=cases.BASE) as tmp:
        file = Path(tmp) / "input.json"
        json_out(file, [[e, int(n)] for e, n in zip(episodes, y[:, 0], strict=True)])
        item = {"meta": definition(), "profile": i, "format": key}
        if i in truth.MODELS:
            truth.verify(i)
            seq = json.loads(
                subprocess.check_output(
                    [adapt_worker.EXE, "hf_ids:" + model(i), file, truth.table(i)]
                )
            )
            item["hf"] = seq
        item["values"] = {
            m: family_eval.call(i, m, file, True, modes=MODES).tolist() for m in MODES
        }
    json_out(path(key, i), item)
    data(key, i)
    print("checked", key, i, y.size, flush=True)


def data(key, i):
    y = reference.targets(key, i)
    stored = read(path(key, i))
    assert (
        stored["meta"] == definition()
        and stored["profile"] == i
        and stored["format"] == key
    )
    assert ("hf" in stored) == (i in truth.MODELS)
    if i in truth.MODELS:
        assert stored["hf"] == read(reference.ids_file(key, i)), (
            key,
            i,
            "HF ID differences",
        )
    estimates = {m: np.array(x) for m, x in stored["values"].items()}
    assert set(estimates) == set(MODES) and all(
        v.shape == y.shape and v.min() > 0 for v in estimates.values()
    )
    for m in ("regular", "stream"):
        np.testing.assert_array_equal(estimates[m], y, err_msg=f"{key}/{i}/{m}")
    for m in ("rolling", "dual_roll", "bytes_add"):
        np.testing.assert_array_equal(estimates[m][:, 0], y[:, 0])
    np.testing.assert_array_equal(
        estimates["dual_auto"][:, 0], estimates["dual_pair"][:, 0]
    )
    np.testing.assert_array_equal(
        np.diff(estimates["dual_auto"]), np.diff(estimates["dual_roll"])
    )
    return y, estimates


def budgets(key, i, y, estimates):
    for op, methods in BUDGETS.items():
        for limit in risk.LIMITS:
            valid = y[:, :-1] <= limit
            for m in methods:
                x = estimates[m]
                a, b = (
                    (y[:, -1], x[:, -1])
                    if op == "whole"
                    else (y[:, 1:][valid], x[:, 1:][valid])
                )
                for reserve in (0, 1, 2, 5, 10):
                    yield {
                        "collection": key,
                        "profile": i,
                        "operation": op,
                        "method": m,
                        "budget": limit,
                        "reserve_pct": reserve,
                        **risk.decisions(a, b, limit, reserve),
                    }


def paired(key, profiles):
    # Collapse across turns and tokenizer configurations *inside* each question.
    # The same resample indices also pair the two serializations.
    indices = np.random.default_rng(44620).integers(0, ISSUES, (10000, ISSUES))
    for metric, old, new in [
        ("delta", "rolling", "dual_roll"),
        ("end", "pair", "dual_pair"),
        ("end", "rolling", "dual_roll"),
        ("net", "rolling", "dual_roll"),
    ]:
        amounts = np.zeros((3, ISSUES), dtype=np.int64)
        for y, estimates in profiles:
            a, b = ac.comparison(y, estimates[old])[metric]
            _, c = ac.comparison(y, estimates[new])[metric]
            for total, x in zip(amounts, (a, abs(a - b), abs(a - c)), strict=True):
                total += x.reshape(ISSUES, -1).sum(axis=1)
        tokens, previous, current = amounts
        total = tokens[indices].sum(axis=1)
        for title, z in (
            ("old", previous),
            ("new", current),
            ("change", current - previous),
        ):
            dist = 100 * z[indices].sum(axis=1) / total
            lo, hi = np.quantile(dist, [0.025, 0.975])
            yield {
                "collection": key,
                "old": old,
                "new": new,
                "metric": metric,
                "summary": title,
                "questions": ISSUES,
                "resamples": len(indices),
                "tokens": int(tokens.sum()),
                "difference": int(z.sum()),
                "pct": round(100 * int(z.sum()) / int(tokens.sum()), 6),
                "lower": round(float(lo), 6),
                "upper": round(float(hi), 6),
            }


def report():
    assert read(PINS) == pins()
    scores, limits, ci, checks = [], [], [], []
    for key in cases.FORMATS:
        samples = []
        for i in EXACT:
            y, values = data(key, i)
            samples.append((y, values))
            checks.append(
                {
                    "collection": key,
                    "profile": i,
                    "model": model(i),
                    "boundaries": int(y.size),
                    "full_differences": int((values["regular"] != y).sum()),
                    "stream_differences": int((values["stream"] != y).sum()),
                    "tokenizers_id_checks": int(y.size) if i in truth.MODELS else 0,
                    "reference": digest(reference.path(key, i)),
                }
            )
            for m, x in values.items():
                for metric, (a, b) in ac.comparison(y, x).items():
                    scores.append(family_eval.statistics(key, i, m, metric, a, b))
            limits.extend(budgets(key, i, y, values))
        ci.extend(paired(key, samples))
    for name, rows in (
        ("accuracy", scores),
        ("controls", checks),
        ("intervals", ci),
        ("budgets", limits),
    ):
        csv_out(name + ".csv", rows, OUTPUT)
    print("checked", sum(r["boundaries"] for r in checks), "search boundaries")
    for r in ci:
        if r["summary"] == "new":
            print(r["collection"], r["new"], r["metric"], r["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--key", choices=cases.FORMATS)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    verify_export()
    adapt_worker.check()
    family_fit.check()
    reference.check()
    if args.op == "score":
        for k in (args.key,) if args.key else cases.FORMATS:
            work = partial(score, key=k, episodes=cases.episodes(k))
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(work, EXACT))
        if not all(path(k, i).exists() for k in cases.FORMATS for i in EXACT):
            print("Score the other format before reporting")
            raise SystemExit
        pin(PINS, pins())
    report()
