"""Check recombination counts and report the per-request cost of reusable fragments."""

import argparse
import functools
import json
import math
from statistics import median

import family_timing
import numpy as np
import splice_benchmark as suite
from boundary_report import export
from energy import digest
from language_report import read_predictions
from profiles import BASE, PROFILES, ROOT
from query_report import stats
from splice_benchmark import (
    CASES,
    DIR,
    JOBS,
    NATIVE,
    OPS,
    REPRESENTATIVE,
    paths,
    weights,
)
from splice_inputs import assembled, examples, outer_parts

REPORT = ROOT / "docs/splice.json"
VALIDATION = DIR / "validation.json"


@functools.cache
def inputs():
    return dict(examples())


@functools.cache
def lengths(group):
    parts = inputs()[group]
    assert parts == json.loads(paths(group)[0].read_bytes())
    left, keys, right = parts
    data = []
    for j, key in enumerate(keys):
        a, b = outer_parts(left, right, j)
        data.append((len(a.encode()), len(key.encode()), len(b.encode())))
    lengths = np.asarray(data, dtype=np.int64)
    full = np.array([len(s.encode()) for s in assembled(parts)])
    np.testing.assert_array_equal(lengths.sum(axis=1), full)
    assert full.max() <= 16384
    return lengths, full


def reference(group, i, sha, files):
    truth = np.fromfile(DIR / f"truth-{group}-{i}.bin", "<u4").astype(np.int64)
    data = read_predictions(
        DIR / f"{group}-{i}.bin", OPS, sha, files, len(truth)
    ).astype(np.int64)
    pred = dict(zip(OPS, data, strict=True))
    _, n = lengths(group)
    assert (data <= n).all()
    np.testing.assert_array_equal((n + 3) // 4, pred["bytes4"])
    np.testing.assert_array_equal(pred["sum_fast"], pred["sum_live"])
    np.testing.assert_array_equal(pred["stream"], pred["reuse_fast"])
    for k, cap in (("fast", 2048), ("balanced", 4096)):
        full = pred["reuse_" + k]
        for op in ("live_", "build_", "insert_", "build_insert_"):
            np.testing.assert_array_equal(full, pred[op + k])
        use = n <= cap
        np.testing.assert_array_equal(full[use], pred[k][use])
    return truth, pred


def panel(group, tables):
    inputs_sha = {p.name: digest(p) for p in paths(group)}
    records = [reference(group, i, tables[i], inputs_sha) for i in REPRESENTATIVE]
    target = np.stack([t for t, _ in records])
    pred = {k: np.stack([row[k] for _, row in records]) for k in OPS}
    pieces, n = lengths(group)
    scores = {k: stats(target, p) for k, p in pred.items()}
    changes = {}
    for k in ("fast", "balanced"):
        gap = pred["sum_" + k] - pred["reuse_" + k]
        changes[k] = {
            "differ": int((gap != 0).sum()),
            "max_tokens": int(abs(gap).max()),
            "mean_tokens": round(float(abs(gap).mean()), 4),
        }
    print(group, {k: v["wape"] for k, v in scores.items()}, flush=True)
    return {
        "inputs": inputs_sha,
        "texts": len(n),
        "pairs": int(target.size),
        "references": {
            PROFILES[i][0]: digest(DIR / f"truth-{group}-{i}.bin")
            for i in REPRESENTATIVE
        },
        "mean_bytes": round(float(n.mean()), 2),
        "range_bytes": [int(n.min()), int(n.max())],
        "median_piece_bytes": np.median(pieces, axis=0).tolist(),
        "sum_differences": changes,
        "methods": scores,
    }


def reuse_threshold(build, live, one_shot):
    # For r calls on fixed outer pieces the amortized cost is
    # (build+(r-1)*live)/r. This includes a new middle on every call.
    if live >= one_shot:
        return None
    return max(1, math.ceil((build - live) / (one_shot - live)))


def costs(timings, build, live):
    results = {}
    for k in ("fast", "balanced"):
        rows = {}
        for name, data in timings.items():
            m = data["methods"]
            rows[name] = {
                unit: reuse_threshold(m[build + k][unit], m[live + k][unit], m[k][unit])
                for unit in ("ns", "uJ")
            }
        by_unit = {}
        for key in ("ns", "uJ"):
            vals = [r[key] for r in rows.values() if r[key] is not None]
            by_unit[key] = median(vals) if len(vals) == len(rows) else None
        results[k] = {"by_family": rows, "median_all": by_unit}
    return results


def report(validate):
    exe = digest(NATIVE / "target/release/v2-benchmark")
    assert exe == (DIR / "validation.sha256").read_text().strip()
    tables = {i: weights(i) for i in REPRESENTATIVE}
    out = {
        "reference": BASE,
        "executable": exe,
        "parameters": {PROFILES[i][0]: v for i, v in tables.items()},
        "validation": {k: panel(k, tables) for k in CASES},
    }
    if not validate:
        assert out == json.loads(VALIDATION.read_bytes())
        out.update(family_timing.measure(suite, JOBS, tables, reference))
        out["break_even"] = {
            k: {
                "join": costs(v, "build_", "live_"),
                "insert": costs(v, "build_insert_", "insert_"),
            }
            for k, v in out["timings"].items()
        }
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    validate = args.stage == "validation"
    export(VALIDATION if validate else REPORT, report(validate), args.check)
