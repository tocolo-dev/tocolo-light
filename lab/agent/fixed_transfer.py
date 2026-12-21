"""Replay the bounded samplers on all four previously labelled agent panels."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adapt_worker
import energy
import family_fit
import family_truth
import feedback
import headroom
import numpy as np
import prospect_cases
import search_eval
import tail_eval
import tail_fit
from adapt_inputs import read
from cache_lab import csv_out, json_out
from labels import EXACT, model
from traces import REPORT, ROOT
from truth import MODELS

WORK = ROOT / "fixed"
OUT = REPORT / "fixed"
METHODS = ("pair", *adapt_worker.FIXED)


def control(panel, k, i):
    if panel == "web":
        return search_eval.data(k, i)[1]["dual_pair"]
    if panel == "web2":
        return np.asarray(read(tail_eval.path(k, i))["values"][tail_fit.CONTROL]["end"])
    stem = k if panel == "coding" else f"short_{k}"
    return np.asarray(
        read(family_truth.BASE / stem / f"predictions-{i}.json")["counts"]["dual_pair"]
    )


def sample(panel, k, i, input_file, target):
    path = WORK / panel / k / f"answers-{i}.json"
    if input_file is not None:
        values = {}
        for method in METHODS:
            files = [input_file, family_fit.pack(i)]
            with energy.worker(
                str(adapt_worker.EXE), files, method + ":" + model(i)
            ) as (_, n, cmd):
                assert n == len(target) and cmd("whole", 1) > 0
                values[method] = cmd("values", 0)[:n]
        json_out(path, values)
    counts = read(path)
    assert tuple(counts) == METHODS
    np.testing.assert_array_equal(counts["pair"], control(panel, k, i)[:, -1])
    if panel == "coding" and i in MODELS:
        prior = read(prospect_cases.ROOT / k / f"predictions-{i}.json")["counts"]
        for name in adapt_worker.FIXED:
            np.testing.assert_array_equal(counts[name], np.asarray(prior[name])[:, -1])
    for method in METHODS:
        estimated = np.asarray(counts[method])
        assert estimated.shape == target.shape and estimated.min() > 0
        d = target - estimated
        yield {
            "panel": panel,
            "format": k,
            "method": method,
            "profile": i,
            "requests": len(d),
            "tokens": int(target.sum()),
            "error": int(abs(d).sum()),
            "under10": int((10 * d > target).sum()),
            "under512": int((d >= 512).sum()),
            "worst": int(d.max(initial=0)),
            "wape": round(100 * int(abs(d).sum()) / int(target.sum()), 6),
        }


def panel_results(panel, k, jobs, score):
    method, y, _ = next(feedback.inputs(panel, k))
    assert method == "rolling"
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        source = None
        if score:
            source = Path(tmp) / "cases.json"
            json_out(source, [[r, 0] for r in headroom.episodes(panel, k)])

        def one(j):
            return list(sample(panel, k, EXACT[j], source, y[j, :, -1]))

        with ThreadPoolExecutor(max_workers=jobs) as executor:
            rows = [r for group in executor.map(one, range(len(EXACT))) for r in group]
    print(panel, k, len(rows), "fixed sample comparisons", flush=True)
    return rows


def summary(rows):
    for panel in feedback.PANELS:
        for k in ("records", "plain"):
            for m in METHODS:
                part = [
                    r
                    for r in rows
                    if (r["panel"], r["format"], r["method"]) == (panel, k, m)
                ]
                assert [r["profile"] for r in part] == list(EXACT)
                totals = {
                    f: sum(r[f] for r in part)
                    for f in ("requests", "tokens", "error", "under10", "under512")
                }
                yield {
                    "panel": panel,
                    "format": k,
                    "method": m,
                    **totals,
                    "wape": round(100 * totals["error"] / totals["tokens"], 6),
                    "passed": sum(r["wape"] <= 5 for r in part),
                    "worst_wape": max(r["wape"] for r in part),
                    "worst": max(r["worst"] for r in part),
                }


def main(jobs, score):
    WORK.mkdir(exist_ok=True)
    family_fit.check()
    assert adapt_worker.check() == read(search_eval.PINS)["worker"]
    rows = []
    for panel in feedback.PANELS:
        for k in ("records", "plain"):
            rows.extend(panel_results(panel, k, jobs, score))
    csv_out("accuracy.csv", rows, OUT)
    csv_out("summary.csv", list(summary(rows)), OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("score", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    main(args.jobs, args.op == "score")
