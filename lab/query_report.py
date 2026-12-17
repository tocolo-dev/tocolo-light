"""Compare synthetic calibration, recent held-out SQL, short titles and earlier inputs."""

import argparse
import functools
import json
from statistics import fmean

import family_timing
import language_report
import numpy as np
import practical_benchmark
import practical_report
import query_benchmark as suite
import transfer_benchmark
import transfer_report
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from profiles import PROFILES, ROOT
from query_benchmark import (
    CONTROLS,
    DIR,
    GROUP,
    JOBS,
    OPS,
    SOURCE,
    VALIDATE,
    check_frozen,
    paths,
    profiles,
)

SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/queries.json"
WHITESPACE = b" \t\r\n\f"
PAIRS = (
    ("query_fast", "fast"),
    ("query_balanced", "balanced"),
    ("partial", "balanced"),
    ("query_pieces", "previous_pieces"),
    ("through160", "query_balanced"),
    ("prose160", "query_balanced"),
)
FOCUS = ("bird_sql", "gretel_sql", "scidocs_title")


def statement(b):
    b = b.lstrip(WHITESPACE).lower()
    return any(
        len(b) > len(k) and b.startswith(k) and b[len(k)] in WHITESPACE
        for k in (b"select", b"with", b"create", b"insert")
    )


@functools.cache
def layout(group):
    raw = [s.encode() for p in paths(group) for s in json.loads(p.read_bytes())]
    b = np.array(list(map(len, raw)))
    c = np.array([len(s.decode()) for s in raw])
    route = np.array([len(s) <= 160 and not statement(s) for s in raw])
    return b, c, route


def source(group, i, files):
    if group == GROUP:
        return np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64), {}
    if group == "practical":
        return practical_report.reference(
            group, i, practical_benchmark.weights(i), files
        )
    return transfer_report.reference(group, i, transfer_benchmark.weights(i), files)


def reference(group, i, sha, files):
    truth, previous = source(group, i, files)
    data = language_report.read_predictions(
        DIR / f"{group}-{i}.bin", OPS, sha, files, len(truth)
    )
    pred = dict(zip(OPS, data.astype(np.int64), strict=True))
    if previous:
        for name in CONTROLS:
            np.testing.assert_array_equal(pred[name], previous[name])
    b, c, route = layout(group)
    assert (data <= b).all()
    np.testing.assert_array_equal(pred["bytes4"], (b + 3) // 4)
    np.testing.assert_array_equal(pred["chars4"], (c + 3) // 4)
    for op, select in (("through160", b <= 160), ("prose160", route)):
        combined = np.where(select, pred["query_pieces"], pred["query_balanced"])
        np.testing.assert_array_equal(pred[op], combined)
    if PROFILES[i][0] == "mistral-legacy":
        np.testing.assert_array_equal(pred["query_pieces"], pred["query_balanced"])
        np.testing.assert_array_equal(pred["previous_pieces"], pred["balanced"])
    return truth, pred


def stats(y, row):
    gap = row - y
    err = abs(gap)
    ratio = 100 * err.sum(axis=1) / y.sum(axis=1)
    bias = 100 * gap.sum(axis=1) / y.sum(axis=1)
    large = y >= 20
    small = y < 20
    return {
        "wape": round(float(ratio.mean()), 5),
        "bias": round(float(bias.mean()), 5),
        "max_wape": round(float(ratio.max()), 5),
        "families_under_5": int((ratio <= 5).sum()),
        "mae": round(float(err.mean()), 5),
        "within_1_under_20": (
            round(100 * float((err[small] <= 1).mean()), 4) if small.any() else None
        ),
        "within_5_pct_20_plus": (
            round(100 * float((20 * err[large] <= y[large]).mean()), 4)
            if large.any()
            else None
        ),
    }


def breakdown(group, y, pred):
    if group == "practical":
        _, fields, _ = practical_report.records()
    elif group == GROUP:
        meta = json.loads((SOURCE / "groups.json").read_bytes())
        parts = np.array([row[1] for row in meta])
        fields = {k: parts == k for k in sorted(set(parts))}
    else:
        return {}
    b, _, route = layout(group)
    out = {}
    for k, use in fields.items():
        t = y[:, use]
        rows = {op: x[:, use] for op, x in pred.items()}
        item = {
            "texts": int(use.sum()),
            "mean_tokens": round(float(t.mean()), 4),
            "median_bytes": float(np.median(b[use])),
            "through160": int((b[use] <= 160).sum()),
            "prose160": int(route[use].sum()),
            "methods": {op: stats(t, x) for op, x in rows.items()},
        }
        if group == GROUP and k in FOCUS:
            # One text per source row within a field. Resample whole rows,
            # keeping the 19 families and all paired estimates together.
            indices = np.flatnonzero(use)
            assert len({meta[j][2] for j in indices}) == len(indices)
            selected = list(dict.fromkeys(a for pair in PAIRS for a in pair))
            strata = [(np.ones(len(indices), dtype=bool), np.arange(len(indices)))]
            draws = practical_report.bootstrap(t, [rows[k] for k in selected], strata)
            boot = dict(zip(selected, draws, strict=True))
            deltas = {}
            for a, z in PAIRS:
                delta = abs(rows[a] - t) - abs(rows[z] - t)
                deltas[a + "_minus_" + z] = {
                    "point_pp": round(
                        float((100 * delta.sum(axis=1) / t.sum(axis=1)).mean()), 5
                    ),
                    "ci95_pp": practical_report.interval(boot[a] - boot[z]),
                    "closer": int((delta < 0).sum()),
                    "tied": int((delta == 0).sum()),
                    "further": int((delta > 0).sum()),
                }
            item["differences"] = deltas
        out[k] = item
    return out


def panel(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    records = [reference(group, i, hashes[i], files) for i in ids]
    y = np.stack([v[0] for v in records])
    pred = {k: np.stack([v[1][k] for v in records]) for k in OPS}
    methods = {k: stats(y, row) for k, row in pred.items()}
    print(group, {k: m["wape"] for k, m in methods.items()}, flush=True)
    out = {
        "files": files,
        "texts": y.shape[1],
        "methods": methods,
        "groups": breakdown(group, y, pred),
        "families": {
            PROFILES[i][0]: {
                op: round(100 * float(abs(x - t).sum()) / float(t.sum()), 5)
                for op, x in p.items()
            }
            for i, (t, p) in zip(ids, records, strict=True)
        },
    }
    for k, m in methods.items():
        assert (
            abs(fmean(r[k] for r in out["families"].values()) - m["wape"]) <= 0.000011
        )
    if group == GROUP:
        raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        independent, checks = language_report.independent_counts(raw, SOURCE, DIR)
        np.testing.assert_array_equal(raw, independent)
        np.testing.assert_array_equal(independent[:, EXACT].T, y)
        out["independent"] = checks
        out["resamples"] = practical_report.REPEATS
        out["bootstrap_seed"] = practical_report.SEED
    return out


def report(stage):
    out = check_frozen()
    hashes = {i: out["tables"][PROFILES[i][0]] for i in EXACT}
    out["validation"] = {k: panel(k, hashes) for k in VALIDATE}
    if stage != "validation":
        out[GROUP] = panel(GROUP, hashes)
    if stage == "report":
        assert json.loads(SCORES.read_bytes()) == out
        out.update(family_timing.measure(suite, JOBS, hashes, reference))
        assert out["timing_protocol"]["executable"] == out["executable"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    path = {"validation": DIR / "validation.json", "scores": SCORES, "report": REPORT}
    export(path[args.stage], report(args.stage), args.check)
