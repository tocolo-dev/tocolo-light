"""Resample by issue, keeping all turns and distinct tokenizer references together."""

import agent_counts as ac
import numpy as np
import repetition
import warning_eval
from cache_lab import csv_out
from traces import REPORT
from truth import MODELS

REPEATS = 10000
PRIMARY = repetition.PROFILES
PANELS = {**repetition.PANELS, "fourth": warning_eval.PANEL}
METHODS = ("rolling", "auto", "scan", "legacy", "pair", "bytes4", "bytes_add", "stream")


def interval(draws, prefix):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {f"{prefix}_lo": round(float(lo), 6), f"{prefix}_hi": round(float(hi), 6)}


def evaluate(name, samples, methods, comparisons, *, profile="pooled", draw_seed=128):
    """Each panel is resampled independently at its original number of issues."""
    rng = np.random.default_rng(draw_seed)
    values = []
    frequencies = []
    for sample in samples:
        assert set(sample) == set(MODELS)
        np.testing.assert_array_equal(sample[10]["truth"], sample[11]["truth"])
        group = PRIMARY if profile == "pooled" else (int(profile),)
        data = {
            k: np.stack([sample[i][k] for i in group], axis=1)
            for k in ("truth", *methods)
        }
        issues, refs, n = data["truth"].shape
        assert refs == len(group) and n >= 2
        a = rng.integers(0, issues, size=(REPEATS, issues))
        keys = (a + np.arange(REPEATS)[:, None] * issues).ravel()
        freq = np.bincount(keys, minlength=REPEATS * issues).reshape(REPEATS, issues)
        frequencies.append(freq)
        values.append(data)
    draws = np.hstack(frequencies).astype(float)
    out = []
    for metric, base in comparisons.items():

        def view(v, metric=metric):
            if metric == "delta":
                return np.diff(v, axis=-1)
            if metric == "end":
                return v[:, :, -1:]
            if metric == "total":
                return v[:, :, 1:]
            if metric == "net":
                return v[:, :, -1:] - v[:, :, :1]
            raise KeyError(metric)

        # Flatten only within an issue. Keep each draw paired across methods.
        def all_cases(key, view=view):
            return np.concatenate(
                [view(row[key]).reshape(len(row[key]), -1) for row in values]
            )

        y = all_cases("truth")
        assert (y > 0).all()
        errs = {k: all_cases(k) - y for k in methods}
        columns = np.column_stack(
            [y.sum(axis=1), *[abs(v).sum(axis=1) for v in errs.values()]]
        )
        sampled = draws @ columns
        wape = 100 * sampled[:, 1:] / sampled[:, :1]
        totals = columns.sum(axis=0)
        pct = 100 * totals[1:] / totals[0]
        ref = methods.index(base)
        for j, (k, errors) in enumerate(errs.items()):
            shortfall = -errors
            large = shortfall >= 512
            severe = large & (shortfall * 10 > y)
            row = {
                "panel": name,
                "profile": profile,
                "method": k,
                "metric": metric,
                "issues": y.shape[0],
                "observations": y.size,
                "tokens": int(y.sum()),
                "abs_error": int(abs(errors).sum()),
                "signed_error": int(errors.sum()),
                "wape_pct": round(float(pct[j]), 6),
                **interval(wape[:, j], "wape"),
                "reference": base,
                "change_pp": round(float(pct[j] - pct[ref]), 6),
                **interval(wape[:, j] - wape[:, ref], "change"),
                "under10": int((shortfall * 10 > y).sum()),
                "over10": int((errors * 10 > y).sum()),
                "p95_abs": int(np.quantile(abs(errors), 0.95, method="higher")),
                "p95_ape_pct": round(
                    float(100 * np.quantile(abs(errors) / y, 0.95, method="higher")), 5
                ),
                "largest_under": int(max(0, shortfall.max())),
                "largest_over": int(max(0, errors.max())),
                "miss512": int(large.sum()),
                "severe": int(severe.sum()),
                "issues_severe": int(severe.any(axis=1).sum()),
                "nonincreasing": int(((errors + y) <= 0).sum()),
                "draws": REPEATS,
            }
            out.append(row)
    return out


def run():
    samples = [{i: ac.read(i, p) for i in MODELS} for p in PANELS.values()]
    rows = []
    comparisons = {
        "delta": "rolling",
        "net": "rolling",
        "end": "pair",
        "total": "rolling",
    }
    for i in ("pooled", *MODELS):
        rows.extend(evaluate("four_sets", samples, METHODS, comparisons, profile=i))
    rows.extend(
        evaluate(
            "confirmation",
            [samples[1]],
            ("rolling", "both", "correct", "quick2", "quick4", "quick1"),
            {"delta": "rolling", "net": "rolling", "total": "rolling"},
        )
    )
    rows.extend(
        evaluate(
            "residual",
            [samples[2]],
            ("rolling", "three", "none_two_2"),
            {"delta": "rolling", "net": "rolling", "total": "rolling"},
        )
    )
    rows.extend(
        evaluate(
            "repetition",
            [samples[3]],
            ("rolling", "length", "replace", "restart"),
            {"delta": "rolling", "net": "rolling", "total": "rolling"},
        )
    )
    csv_out("intervals.csv", rows, REPORT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    run()
