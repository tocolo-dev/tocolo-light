"""Verify prefix counts, edit errors and anchored sampling before reporting timings."""

import argparse
import functools
import json

import family_timing
import grid_audit
import grid_benchmark as suite
import grid_inputs as edits
import lexicon_edges
import lexicon_report as phrases
import numpy as np
import policy_report
import practical_report as paired
from boundary_report import export
from energy import digest
from grid_benchmark import DIR, EXACT, JOBS, OPS, VALIDATE, policy, prior
from guard_report import scores
from language_report import read_predictions
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/grid.json"
equal = np.testing.assert_array_equal
PAIRS = (
    ("grid_fast", "next_fast"),
    ("grid_full", "next_balanced"),
    ("grid_four", "selective"),
    ("grid_half", "selective"),
    ("grid_quarter", "selective"),
    ("prefix512", "short_selective"),
    ("fade512", "short_selective"),
    ("prefix4096", "separated"),
    ("fade4096", "separated"),
    ("fade_quarter", "separated"),
)


@functools.cache
def baseline():
    return json.loads(policy.FROZEN.read_bytes())["parameters"]


@functools.lru_cache(1)
def details(g):
    _, n, mask, heads, tails, cuts = suite.layout(g)
    fragments = {}
    if heads:
        for name, rows in (("heads", heads), ("tails", tails)):
            f = suite.packed(g, name)
            assert list(rows) == json.loads(f.read_bytes())
            fragments[name] = {f.name: digest(f)}
    return (
        np.array(n),
        np.array(mask),
        fragments,
        {k: np.asarray(v, dtype=np.int64).reshape(-1, 3).T for k, v in cuts.items()},
    )


def pieces(g, i, sha, tag):
    _, _, _, heads, tails, _ = suite.layout(g)
    _, _, files, _ = details(g)
    ops, items = (
        (("separated",), heads)
        if tag == "heads"
        else (("grid_four", "next_balanced"), tails)
    )
    pred = read_predictions(
        DIR / f"{tag}-{g}-{i}.bin", ops, sha, files[tag], len(items)
    )
    return dict(zip(ops, pred.astype(np.int64), strict=True))


def earlier(g, i, sha, files):
    if g in ("edits", "edges"):
        folder = DIR if g == "edits" else lexicon_edges.OUT
        return np.fromfile(folder / f"truth-{i}.bin", "<u4").astype(np.int64), {}
    if g in prior.GROUPS or g in prior.VALIDATE:
        y = phrases.truth(g, i, files)
        old = read_predictions(
            prior.DIR / f"{g}-{i}.bin", prior.OPS, sha, files, len(y)
        )
        return y, dict(zip(prior.OPS, old, strict=True))
    return policy_report.reference(g, i, baseline()[PROFILES[i][0]], files)


def reference(g, i, sha, files):
    n, use, fragments, cuts = details(g)
    y, old = earlier(g, i, sha, files)
    assert len(n) == len(y) and (y > 0).all()
    methods = (*OPS, "regular") if g == "edits" else OPS
    values = read_predictions(DIR / f"{g}-{i}.bin", methods, sha, files, len(y))
    pred = dict(zip(methods, values.astype(np.int64), strict=True))
    if g == "edits":
        equal(pred.pop("regular"), y)
    for k, row in pred.items():
        assert (row <= n).all()
        if k in old:
            equal(row, old[k])
    equal(pred["bytes4"], (n + 3) // 4)
    equal(pred["separated"][~use], pred["selective"][~use])
    equal(
        pred["short_selective"],
        np.where(n <= 512, pred["separated"], pred["selective"]),
    )
    small = n <= 2055
    equal(pred["grid_fast"][small], pred["grid_four"][small])
    full = n <= 4103
    equal(pred["grid_full"][full], pred["next_balanced"][full])
    if fragments:
        heads = pieces(g, i, sha, "heads")["separated"]
        tails = pieces(g, i, sha, "tails")["grid_four"]
    initial = prior.fit.path(i, "cost").read_bytes()[0]
    for cap, (indices, h, t) in cuts.items():
        base = pred["grid_four"]
        plain = np.where((n <= cap) & use, pred["separated"], base)
        if len(indices):
            plain[indices] = np.clip(heads[h] + tails[t] - initial, 1, n[indices])
        equal(pred[f"prefix{cap}"], plain)
        span = cap // 4
        a = np.where(use, np.clip(cap - n, 0, span), 0)
        for key in ("grid_four", "grid_quarter"):
            if key == "grid_quarter" and cap != 4096:
                continue
            v = (a * pred["separated"] + (span - a) * pred[key] + span // 2) // span
            name = f"fade{cap}" if key == "grid_four" else "fade_quarter"
            equal(pred[name], v)
    return y, pred


def read_group(g, snap):
    tables = snap["parameters"]
    data = {
        i: reference(g, i, tables[PROFILES[i][0]], snap["inputs"][g]) for i in EXACT
    }
    return np.stack([v[0] for v in data.values()]), {i: v[1] for i, v in data.items()}


def receipt(g):
    prefixes = [g]
    files = {}
    for part, hashes in details(g)[2].items():
        files.update(hashes)
        prefixes.append(part + "-" + g)
    for prefix in prefixes:
        for i in EXACT:
            for ext in ("bin", "json"):
                name = f"{prefix}-{i}.{ext}"
                files[name] = digest(DIR / name)
    return files


def audit(new, check):
    frozen = suite.check_frozen()
    result = {"frozen": digest(suite.FROZEN), "checks": {}, "files": {}}
    for g in ("edits",) if new else VALIDATE:
        _, rows = read_group(g, frozen)
        texts, _, _, _, tails, _ = suite.layout(g)
        evidence = {"full": grid_audit.verify(texts, rows)}
        if tails:
            parts = {
                i: pieces(g, i, frozen["parameters"][PROFILES[i][0]], "tails")
                for i in EXACT
            }
            evidence["tails"] = grid_audit.verify(list(tails), parts, only_four=True)
        result["checks"][g] = evidence
        result["files"].update(receipt(g))
        print("Reproduced all positions", g, evidence["full"], flush=True)
    export(
        DIR / ("audit-edits.json" if new else "audit-validation.json"), result, check
    )


def describe(delta, actual):
    mag = np.abs(delta - actual)
    return {
        "mean_abs": round(float(mag.mean()), 5),
        "p95_abs": int(np.quantile(mag, 0.95, method="higher")),
        "p99_abs": int(np.quantile(mag, 0.99, method="higher")),
        "max_abs": int(mag.max()),
        "over_one": int((mag > 1).sum()),
        "over_five": int((mag > 5).sum()),
        "over_twenty": int((mag > 20).sum()),
        "false_decreases": int(((delta < 0) & (actual >= 0)).sum()),
    }


def paired_changes(actual, estimates, groups, comparisons=PAIRS):
    """Resample source documents, retaining all lengths and families together."""
    pairs = np.array(
        [
            (abs(estimates[a] - actual) - abs(estimates[b] - actual)).sum(0)
            for a, b in comparisons
        ]
    ).T
    assert actual.shape[1] == len(groups) == len(pairs)
    _, ids = np.unique(groups, return_inverse=True)
    n = int(ids.max() + 1)
    by_row = np.zeros((n, len(comparisons) + 1), np.float64)
    np.add.at(by_row[:, :-1], ids, pairs)
    np.add.at(by_row[:, -1], ids, len(actual))
    rng = np.random.default_rng(paired.SEED)
    draws = []
    for j in range(0, paired.REPEATS, 64):
        k = min(paired.REPEATS - j, 64)
        index = rng.integers(n, size=(k, n))
        total = by_row[index].sum(1)
        draws.append(total[:, :-1] / total[:, [-1]])
    values = np.concatenate(draws)
    mean = pairs.sum(0) / actual.size
    return {
        "clusters": n,
        "repeats": paired.REPEATS,
        "seed": paired.SEED,
        "mean_abs_difference_tokens": {
            f"{a}_minus_{b}": {
                "point": round(float(mean[j]), 5),
                "ci95": [
                    round(float(x), 5)
                    for x in np.quantile(values[:, j], [0.025, 0.975])
                ],
            }
            for j, (a, b) in enumerate(comparisons)
        },
    }


def transitions(y, z, tags, ops=OPS, comparisons=PAIRS):
    """The reference is the exact change at the same insertion position."""
    index = {name: i for i, name in enumerate(edits.NAMES)}
    names = np.array([row[0] for row in tags])
    groups = np.array([f"{row[0]}-{row[1]}" for row in tags])
    kind = np.array([row[2] for row in tags])
    limit = np.array([row[3] for row in tags])
    assert len(tags) * len(index) == y.shape[1]
    axes = {
        "all": np.ones(len(tags), bool),
        "edge": kind == "edge",
        "between": kind == "between",
    }
    axes.update({name: names == name for name in edits.SOURCES})
    axes.update({str(k): (kind == "edge") & (limit == k) for k in edits.LIMITS})
    axes.update(
        {f"{lo}-{hi}": (kind == "between") & (limit == lo) for lo, hi in edits.BANDS}
    )

    def change(matrix, source, target):
        v = matrix.reshape(len(matrix), len(tags), len(index))
        return v[:, :, index[target]] - v[:, :, index[source]]

    reports = {}
    for source, target in (
        ("before", "prefix"),
        ("prefix", "append"),
        ("append", "after"),
        ("prefix", "front"),
        ("prefix", "middle"),
    ):
        actual = change(y, source, target)
        estimates = {k: change(z[k], source, target) for k in ops}
        groups_by_name = {}
        for label, use in axes.items():
            if label not in ("all", "edge", "between") and target != "append":
                continue
            view = actual[:, use]
            assert view.size
            summary = {
                "edits": int(use.sum()),
                "source_rows": len(set(groups[use])),
                "observations": int(view.size),
                "actual_abs_max": int(abs(view).max()),
                "methods": {
                    k: describe(values[:, use], view) for k, values in estimates.items()
                },
            }
            if label in ("all", "edge", "between") and target in (
                "append",
                "front",
                "middle",
            ):
                summary["paired"] = paired_changes(
                    view,
                    {k: v[:, use] for k, v in estimates.items()},
                    groups[use],
                    comparisons,
                )
            groups_by_name[label] = summary
        reports[target] = groups_by_name
    return reports


def series(name, frozen):
    groups = ("edits",) if name == "test" else VALIDATE
    path = DIR / ("audit-edits.json" if name == "test" else "audit-validation.json")
    audit = json.loads(path.read_bytes())
    assert audit["frozen"] == digest(suite.FROZEN)
    assert tuple(audit["checks"]) == tuple(groups)
    verified = {}
    results = {}
    for g in groups:
        y, pred = read_group(g, frozen)
        z = {k: np.stack([pred[i][k] for i in EXACT]) for k in OPS}
        verified.update(receipt(g))
        entry = {
            "texts": y.shape[1],
            "verified": audit["checks"][g],
            "methods": {k: scores(y, z[k]) for k in OPS},
            "by_family": {
                PROFILES[i][0]: {
                    k: round(float(100 * abs(row - y[j]).sum() / y[j].sum()), 5)
                    for k, row in pred[i].items()
                }
                for j, i in enumerate(EXACT)
            },
        }
        if g == "edges":
            _, tags = lexicon_edges.build()
            entry["caps"] = {}
            for cap in lexicon_edges.CAPS:
                active = np.array([r[1] == "cap" and r[2] == cap for r in tags])
                entry["caps"][str(cap)] = lexicon_edges.edits(
                    y[:, active], {k: t[:, active] for k, t in z.items()}
                )
        if g == "edits":
            entry["changes"] = transitions(y, z, json.loads(edits.KEYS.read_bytes()))
        results[g] = entry
        print(
            g, {k: round(v["wape"], 3) for k, v in entry["methods"].items()}, flush=True
        )
    assert audit["files"] == verified
    return {"audit": digest(path), "groups": results}


def report(stage):
    info = suite.check_frozen()
    info["validation"] = series("validation", info)
    if stage != "validation":
        assert info == json.loads(PRIOR.read_bytes())
        info["test"] = series("test", info)
    if stage == "report":
        assert info == json.loads(SCORES.read_bytes())
        tables = {i: info["parameters"][PROFILES[i][0]] for i in EXACT}
        info.update(family_timing.measure(suite, JOBS, tables, reference))
        assert info["timing_protocol"]["executable"] == info["executable"]
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=("audit-validation", "audit-edits", "validation", "scores", "report"),
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.stage.startswith("audit"):
        audit(args.stage == "audit-edits", args.check)
    else:
        target = {"validation": PRIOR, "scores": SCORES, "report": REPORT}[args.stage]
        export(target, report(args.stage), args.check)
