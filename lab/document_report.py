"""Quantify accuracy, tail risk and sample budgets on intact documents."""

import argparse
import functools
import json

import confirm_report as previous
import document_benchmark as suite
import family_timing
import numpy as np
import practical_report as paired
from boundary_count import EXACT
from boundary_report import export
from document_benchmark import (
    DIR,
    GROUP,
    JOBS,
    METHODS,
    OPS,
    REPRESENTATIVE,
    SOURCE,
    VALIDATE,
    check_frozen,
    paths,
)
from energy import digest
from language_report import independent_counts, read_predictions
from profiles import PROFILES, ROOT
from query_report import stats

REPORT = ROOT / "docs/documents.json"
PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
WINDOWS = (512, 1024, 2048, 4096)
PERCENTS = (2, 3, 4)


@functools.cache
def lengths(group):
    texts = [s for path in paths(group) for s in json.loads(path.read_bytes())]
    b = np.array([len(t.encode()) for t in texts])
    c = np.array(list(map(len, texts)))
    return b, c


@functools.cache
def earlier():
    return suite.previous.check_frozen()["parameters"]


def reference(group, i, sha, files):
    if group == GROUP:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        control = {}
    else:
        y, control = previous.reference(group, i, earlier()[PROFILES[i][0]], files)
    matrix = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, matrix.astype(np.int64), strict=True))
    b, c = lengths(group)
    assert (matrix <= b).all()
    equal = np.testing.assert_array_equal
    equal(p["bytes4"], (b + 3) // 4)
    equal(p["chars4"], (c + 3) // 4)
    if control:
        for k in ("bytes4", "chars4", "next_fast", "next_balanced"):
            equal(p[k], control[k])
    for k, n in (
        ("fixed512", 512),
        ("fixed1024", 1024),
        ("next_fast", 2048),
        ("fixed8192", 4096),
    ):
        a = b <= n
        equal(p[k][a], p["fixed4096"][a])
    bigger = b > 4100
    last, cap = p["fixed4096"], np.minimum(4096, b)
    for x in PERCENTS:
        budget, value = p[f"budget{x}"], p[f"stop{x}"]
        assert (budget <= cap).all()
        equal(budget[~bigger], cap[~bigger])
        assert np.isin(budget[bigger], WINDOWS).all()
        equal(value[budget == cap], last[budget == cap])
        last, cap = value, budget
    return y, p


def allocations(b, budgets):
    long = b > 4100
    return {
        k: {
            "mean_bytes": round(float(v.mean()), 2),
            "eligible": int(v[:, long].size),
            "counts_by_budget": {str(n): int((v[:, long] == n).sum()) for n in WINDOWS},
        }
        for k, v in budgets.items()
    }


def tails(y, a):
    use = y >= 20
    r = 100 * (a[use] - y[use]) / y[use]
    tail = np.quantile(abs(r), [0.5, 0.90, 0.95, 0.99, 1], method="higher")
    return {
        "count_20_plus": len(r),
        "absolute_percentiles": {
            str(k): round(float(v), 5)
            for k, v in zip((50, 90, 95, 99, 100), tail, strict=True)
        },
        "undercount_above_10_pct": round(100 * float((r < -10).mean()), 5),
        "overcount_above_10_pct": round(100 * float((r > 10).mean()), 5),
    }


def uncertainty(y, p, parts):
    strata = [(use, np.arange(use.sum())) for use in parts.values()]
    draws = paired.bootstrap(y, list(p.values()), strata)
    estimates = dict(zip(p, draws, strict=True))
    pairs = [
        (f"stop{x}", baseline)
        for x in PERCENTS
        for baseline in ("fixed512", "fixed1024", "next_fast", "fixed4096")
    ] + [
        ("next_balanced", "next_fast"),
        ("fixed4096", "next_fast"),
        ("fixed8192", "next_balanced"),
    ]
    return {
        "seed": paired.SEED,
        "repeats": paired.REPEATS,
        "ci95_wape": {k: paired.interval(draw) for k, draw in estimates.items()},
        "ci95_difference_pp": {
            a + "_minus_" + b: paired.interval(estimates[a] - estimates[b])
            for a, b in pairs
        },
    }


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    ids = EXACT if group == GROUP else REPRESENTATIVE
    rows = [reference(group, i, tables[i], files) for i in ids]
    y = np.stack([t for t, _ in rows])
    p = {k: np.stack([v[k] for _, v in rows]) for k in METHODS}
    budgets = {
        f"stop{x}": np.stack([v[f"budget{x}"] for _, v in rows]) for x in PERCENTS
    }
    b = lengths(group)[0]
    out = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "median_bytes": float(np.median(b)),
        "min_bytes": int(b.min()),
        "max_bytes": int(b.max()),
        "pairs": int(y.size),
        "token_count": int(y.sum()),
        "methods": {k: stats(y, v) for k, v in p.items()},
        "budgets": allocations(b, budgets),
        "tails": {k: tails(y, v) for k, v in p.items()},
        "families": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(row[k] - t).sum()) / float(t.sum()), 5)
                for k in METHODS
            }
            for i, (t, row) in zip(ids, rows, strict=True)
        },
    }
    if group == GROUP:
        raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, audit = independent_counts(raw, SOURCE, DIR)
        np.testing.assert_array_equal(truth, raw)
        np.testing.assert_array_equal(truth[:, EXACT].T, y)
        out["independent"] = audit
        meta = json.loads((SOURCE / "groups.json").read_bytes())
        kinds = np.array([k for _, k, _ in meta])
        assert len(kinds) == len(b)
        parts = {k: kinds == k for k in sorted(set(kinds))}
        out["uncertainty"] = uncertainty(y, p, parts)
        out["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        for n in (4096, 8192, 32768, 131076):
            parts[f"above_{n}_bytes"] = b > n
        out["groups"] = {
            k: {
                **previous.breakdown(b, y, p, use),
                "budgets": allocations(
                    b[use], {key: v[:, use] for key, v in budgets.items()}
                ),
            }
            for k, use in parts.items()
            if use.any()
        }
    print(
        group, {k: round(t["wape"], 3) for k, t in out["methods"].items()}, flush=True
    )
    return out


def sampled():
    # Only read the sampled counts after family_timing has validated the
    # exact counts, all three repetitions and their input/table hashes.
    truth, predictions = [], []
    for i in EXACT:
        run = json.loads(suite.runfile(GROUP, i, 0).read_bytes())
        truth.append(run["counts"]["regular"])
        predictions.append(run["counts"]["sampled"])
    y = np.array(truth)
    p = np.array(predictions)
    short = lengths(GROUP)[0] <= 131076
    np.testing.assert_array_equal(p[:, short], y[:, short])
    return {
        "all": stats(y, p),
        "above_131076_bytes": stats(y[:, ~short], p[:, ~short]),
        "different": int((p != y).sum()),
        "tails": tails(y, p),
    }


def report(stage):
    result = check_frozen()
    tables = {i: result["parameters"][PROFILES[i][0]] for i in EXACT}
    result["validation"] = {name: panel(name, tables) for name in VALIDATE}
    if stage != "validation":
        assert result == json.loads(PRIOR.read_bytes())
        result[GROUP] = panel(GROUP, tables)
    if stage == "report":
        assert result == json.loads(SCORES.read_bytes())
        result.update(family_timing.measure(suite, JOBS, tables, reference))
        assert result["timing_protocol"]["executable"] == result["executable"]
        result["sampled"] = sampled()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
