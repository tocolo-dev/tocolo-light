"""Compare lookup widths while proving equivalence across memory layouts."""

import argparse
import functools
import json

import family_timing
import numpy as np
import policy_report
import practical_report as paired
import projection_report
import suffix_benchmark as suite
from boundary_fit import windows
from boundary_labels import OUT
from boundary_report import export
from energy import digest
from han_report import accuracy
from language_report import read_predictions
from profiles import PROFILES, ROOT
from suffix_benchmark import (
    DIR,
    EXACT,
    GROUPS,
    JOBS,
    VALIDATE,
    check_frozen,
    families,
    operations,
    paths,
)

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/suffix.json"
equal = np.testing.assert_array_equal


@functools.cache
def layout(group):
    texts = [s for f in paths(group) for s in json.loads(f.read_bytes())]
    return texts, np.array([len(s.encode()) for s in texts])


@functools.cache
def controls(path):
    return json.loads(path.read_bytes())["parameters"]


def reference(group, i, sha, files):
    prior = policy_report if group in GROUPS else projection_report
    table = controls(prior.suite.FROZEN)[PROFILES[i][0]]
    y, old = prior.reference(group, i, table, files)
    ops = operations(group)
    pred = read_predictions(DIR / f"{group}-{i}.bin", ops, sha, files, len(y))
    b = layout(group)[1]
    assert (pred <= b).all()
    p = dict(zip(ops, pred.astype(np.int64), strict=True))
    for k in ("direct4", "next_fast", "next_balanced"):
        equal(p[k], old[k])
    if group in VALIDATE:
        equal(p["suffix2"], old["low02"])
    else:
        equal(p["bytes4"], old["bytes4"])
        equal(p["chars4"], old["chars4"])
    for w in (2, 3, 4):
        for mode in ("adjacent", "packed"):
            equal(p[f"{mode}{w}"], p[f"suffix{w}"])
    for w in (3, 4):
        equal(p[f"switch{w}"], np.where(b <= 128, p["next_balanced"], p[f"suffix{w}"]))
    return y, p


def audit(group, rows):
    texts, b = layout(group)
    selected = [
        j
        for j, s in enumerate(texts)
        if b[j] <= 4096 and len(set(s)) > 1 and not (s.isascii() and s.isdigit())
    ]
    if not selected:
        return 0
    words, n, ptr = windows([texts[j].encode() for j in selected], 2)
    for w in (2, 3, 4):
        keys = words & ((1 << (24 + w)) - 1)
        for i, (_, p) in zip(families(group), rows, strict=True):
            name = PROFILES[i][0]
            table = np.memmap(OUT / f"suffix-{w}-{name}.bin", dtype="u1", mode="r")
            assert len(table) == 1 << (24 + w)
            total = np.add.reduceat(table[keys].astype(np.int64) - 64, ptr[:-1])
            expected = np.clip((total + 32) >> 6, 1, n)
            equal(expected, p[f"suffix{w}"][selected])
    return len(selected) * len(rows)


def uncertainty(y, preds, ids, sources):
    strata = []
    for source in sorted(set(sources)):
        use = sources == source
        _, labels = np.unique(ids[use], return_inverse=True)
        strata.append((use, labels))
    trials = dict(
        zip(preds, paired.bootstrap(y, list(preds.values()), strata), strict=True)
    )
    differences = {}
    for a, ref in (
        ("suffix2", "direct4"),
        ("suffix3", "suffix2"),
        ("suffix3", "direct4"),
        ("suffix3", "next_fast"),
        ("suffix4", "suffix3"),
        ("suffix4", "next_fast"),
        ("switch3", "suffix3"),
        ("switch3", "next_fast"),
        ("switch3", "next_balanced"),
        ("switch4", "suffix4"),
        ("switch4", "next_fast"),
        ("switch4", "next_balanced"),
    ):
        diff = np.abs(preds[a] - y) - np.abs(preds[ref] - y)
        changes = 100 * diff.sum(axis=1) / y.sum(axis=1)
        differences[f"{a}_minus_{ref}"] = {
            "point_pp": round(float(changes.mean()), 5),
            "ci95_pp": paired.interval(trials[a] - trials[ref]),
            "families_improved": int((changes < 0).sum()),
        }
    return {"seed": paired.SEED, "repeats": paired.REPEATS, "differences": differences}


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    rows = [reference(group, i, tables[i], files) for i in families(group)]
    y = np.stack([t for t, _ in rows])
    unique = [k for k in operations(group) if not k.startswith(("packed", "adjacent"))]
    pred = {k: np.stack([z[k] for _, z in rows]) for k in unique}
    b = layout(group)[1]
    result = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "reconstructed_per_width": audit(group, rows),
        "methods": {k: accuracy(y, z) for k, z in pred.items()},
        "by_family": {
            PROFILES[i][0]: {
                k: round(float(100 * abs(z[k] - t).sum() / t.sum()), 5) for k in unique
            }
            for i, (t, z) in zip(families(group), rows, strict=True)
        },
    }
    if group in GROUPS:
        _, ids, sources = policy_report.metadata(group)
        result["paired"] = uncertainty(y, pred, ids, sources)
        result["sources"] = {}
        for name in sorted(set(sources)):
            use = sources == name
            result["sources"][name] = {
                k: accuracy(y[:, use], z[:, use]) for k, z in pred.items()
            }
        ref = json.loads(policy_report.SCORES.read_bytes())[group]
        for k in ("direct4", "next_fast", "next_balanced"):
            assert result["methods"][k] == ref["methods"][k]
    print(
        group,
        {k: round(v["wape"], 3) for k, v in result["methods"].items()},
        flush=True,
    )
    return result


def report(stage):
    snap = check_frozen()
    tables = {i: snap["parameters"][PROFILES[i][0]] for i in EXACT}
    snap["validation"] = {g: panel(g, tables) for g in VALIDATE}
    if stage != "validation":
        assert snap == json.loads(PRIOR.read_bytes())
        for g in GROUPS:
            snap[g] = panel(g, tables)
    if stage == "report":
        assert snap == json.loads(SCORES.read_bytes())
        snap.update(family_timing.measure(suite, JOBS, tables, reference))
        assert snap["timing_protocol"]["executable"] == snap["executable"]
    return snap


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
