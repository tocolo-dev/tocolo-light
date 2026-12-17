"""Audit the two Rust engines and calculate paired source-row bootstrap intervals."""

import argparse
import json

import family_timing
import language_report
import numpy as np
import practical_benchmark as suite
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from practical_benchmark import DIR, ENGINES, GROUP, JOBS, OPS, SOURCE, check_frozen
from profiles import PROFILES, ROOT
from transfer_report import distribution

REPORT = ROOT / "docs/practical.json"
SCORES = DIR / "scores.json"
PAIRS = (
    ("balanced", "fast"),
    ("balanced", "v2balanced"),
    ("fast", "v2fast"),
    ("suffix", "direct"),
    ("fold", "corrected"),
    ("fold2048", "fast"),
    ("delta2048", "balanced"),
)
STUDY = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))
SEED = 332058
REPEATS = 2000


def load(group, i, sha, files, size):
    merged = {}
    assert group == GROUP
    for name, engine in ENGINES:
        p = DIR / name / f"{group}-{i}.bin"
        m = language_report.read_predictions(p, engine.OPS, sha[name], files, size)
        for op, row in zip(engine.OPS, m, strict=True):
            if op in merged:
                np.testing.assert_array_equal(row, merged[op])
            merged[op] = row
    for op in suite.packed.EQUIVALENT:
        np.testing.assert_array_equal(merged[op], merged["balanced"])
    return np.array([merged[k] for k in OPS], dtype=np.int64)


def reference(group, i, sha, files):
    y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
    return y, dict(zip(OPS, load(group, i, sha, files, len(y)), strict=True))


def records():
    rows = json.loads((SOURCE / "groups.json").read_bytes())
    y = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    assert y.shape == (len(rows), len(PROFILES))
    kinds = np.array([r[1] for r in rows])
    groups = np.array([r[1].split("_", 1)[0] for r in rows])
    assert set(groups) == {"swe", "sql", "science", "hermes"}
    parts = {k: kinds == k for k in sorted(set(kinds))}
    strata = []
    for g in sorted(set(groups)):
        parts[g] = use = groups == g
        ids = np.array([r[2] for r in rows])[use]
        _, index = np.unique(ids, return_inverse=True)
        strata.append((use, index))
    return y, parts, strata


def bootstrap(truth, estimates, strata, repeats=REPEATS):
    # Columns group the true counts and absolute misses for every method
    # across all families. Each resample applies one shared set of weights.
    y = truth.T
    data = np.stack([y, *(abs(x.T - y) for x in estimates)], axis=1)
    matrix = data.reshape(len(y), -1)
    clusters = []
    for use, ids in strata:
        source = np.zeros((ids.max() + 1, matrix.shape[1]), np.float64)
        np.add.at(source, ids, matrix[use])
        clusters.append(source)
    rng = np.random.default_rng(SEED)
    samples = []
    left = repeats
    while left > 0:
        k = min(64, left)
        acc = np.zeros((k, matrix.shape[1]), np.float64)
        for source in clusters:
            n = len(source)
            draw = rng.integers(n, size=(k, n))
            draw += n * np.arange(k)[:, None]
            weights = np.bincount(draw.ravel(), minlength=k * n).reshape(k, n)
            acc += weights.astype(np.float64) @ source
        s = acc.reshape(k, 1 + len(estimates), len(truth))
        assert (s[:, 0] > 0).all()
        samples.append((100 * s[:, 1:] / s[:, :1]).mean(axis=2))
        left -= k
    return np.vstack(samples).T


def interval(v):
    return [round(float(a), 5) for a in np.quantile(v, (0.025, 0.975))]


def audit(target, hashes, files, strata):
    y = target[:, EXACT].T
    sizes = np.array(
        [len(t.encode()) for t in json.loads((DIR / "inputs.json").read_bytes())]
    )
    pred = np.stack(
        [load(GROUP, i, hashes[i], files, len(target)) for i in EXACT], axis=1
    )
    assert (pred <= sizes).all()
    outcomes = dict(zip(OPS, pred, strict=True))
    for name, op in (("suffix", "suffix"), ("fold", "fold"), ("delta", "balanced")):
        small = sizes <= 2048
        np.testing.assert_array_equal(
            outcomes[name + "2048"][:, small], outcomes[op][:, small]
        )
    draws = bootstrap(y, [outcomes[k] for k in STUDY], strata)
    resampled = dict(zip(STUDY, draws, strict=True))
    diffs = {}
    for a, b in PAIRS:
        delta = abs(outcomes[a] - y) - abs(outcomes[b] - y)
        diffs[f"{a}_minus_{b}"] = {
            "point_pp": round(
                float((100 * delta.sum(axis=1) / y.sum(axis=1)).mean()), 5
            ),
            "ci95_pp": interval(resampled[a] - resampled[b]),
            "first_closer": int((delta < 0).sum()),
            "tied": int((delta == 0).sum()),
            "second_closer": int((delta > 0).sum()),
        }
    return {
        "resamples": REPEATS,
        "seed": SEED,
        "clusters": sum(int(index.max() + 1) for _, index in strata),
        "comparisons": int(y.size),
        "ci95_wape": {k: interval(v) for k, v in resampled.items()},
        "differences": diffs,
        "pooled": {
            op: distribution(y.ravel(), outcomes[op].ravel())
            for op in ("fast", "balanced", "bytes4", "chars4", "fold")
        },
    }


def report(validation):
    out = check_frozen()
    hashes = {i: out["tables"][PROFILES[i][0]] for i in EXACT}
    files = {p.name: digest(p) for p in suite.paths(GROUP)}
    target, parts, strata = records()
    data = language_report.aggregate(
        GROUP, hashes, files, OPS, load, target, parts, None, (SOURCE, DIR)
    )
    assert all(r["differences"] == 0 for r in data["independent"]["checks"].values())
    out["practical"] = data
    out["diagnostics"] = audit(target, hashes, files, strata)
    for op, result in data["methods"].items():
        print(op, result["wape"], result["max_wape"], result["within_5_pct_20_plus"])
    if not validation:
        assert json.loads(SCORES.read_bytes()) == out
        out.update(family_timing.measure(suite, JOBS, hashes, reference))
        assert out["executables"]["packed"] == out["timing_protocol"]["executable"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    validation = args.stage == "scores"
    export(SCORES if validation else REPORT, report(validation), args.check)
