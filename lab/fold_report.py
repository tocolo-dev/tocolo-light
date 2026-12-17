"""Verify packed estimators against the preview's inputs and exact reference counts."""

import argparse
import json
from statistics import fmean

import family_timing
import fold_benchmark as suite
import numpy as np
import transfer_benchmark as old
import transfer_report
from boundary_report import export
from energy import BASE, digest
from fold_benchmark import DIR, EQUIVALENT, JOBS, OPS, VALIDATE, paths, weights
from language_report import read_predictions
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/fold.json"
VALIDATION = DIR / "validation.json"


def reference(group, i, sha, files):
    y, earlier = transfer_report.reference(group, i, old.weights(i), files)
    values = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    rows = dict(zip(OPS, values, strict=True))
    for op in suite.CONTROLS:
        np.testing.assert_array_equal(rows[op], earlier[op])
    for op in EQUIVALENT:
        np.testing.assert_array_equal(rows[op], earlier["balanced"])
    sizes, _ = transfer_report.lengths(group)
    for name, op in (("fold", "fold"), ("suffix", "suffix"), ("delta", "balanced")):
        short = sizes <= 2048
        np.testing.assert_array_equal(rows[name + "2048"][short], rows[op][short])
    for col in values:
        assert np.all(col <= sizes)
    return y, rows


def measure(truth, row):
    mask = truth >= 20
    diff = row.astype(np.int64) - truth
    err = np.abs(diff)
    return {
        "wape": round(100 * float(err.sum()) / float(truth.sum()), 5),
        "bias": round(100 * float(diff.sum()) / float(truth.sum()), 5),
        "within_five_pct_20_plus": (
            round(100 * float((20 * err[mask] <= truth[mask]).mean()), 5)
            if mask.any()
            else None
        ),
    }


def report(validation):
    sha = {i: weights(i) for group, i in old.JOBS if group == "transfer"}
    out = {"reference": BASE, "tables": {PROFILES[i][0]: h for i, h in sha.items()}}
    for group in VALIDATE:
        files = {p.name: digest(p) for p in paths(group)}
        data = {}
        for g, i in old.JOBS:
            if g != group:
                continue
            truth, rows = reference(group, i, sha[i], files)
            data[PROFILES[i][0]] = {
                k: measure(truth, v) for k, v in rows.items() if k not in EQUIVALENT
            }
        methods = {}
        for key in next(iter(data.values())):
            errors = [v[key]["wape"] for v in data.values()]
            methods[key] = {
                "wape": round(fmean(errors), 4),
                "max_wape": max(errors),
                "under_five": sum(n <= 5 for n in errors),
            }
        print(group, {k: v["wape"] for k, v in methods.items()}, flush=True)
        out[group] = {
            "files": files,
            "documents": len(truth),
            "methods": methods,
            "families": data,
        }
    if not validation:
        assert json.loads(VALIDATION.read_bytes()) == out
        out.update(family_timing.measure(suite, JOBS, sha, reference))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    validation = args.stage == "validation"
    export(VALIDATION if validation else REPORT, report(validation), args.check)
