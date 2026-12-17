"""Validate previous controls, recalibration, tails and energy on a new test."""

import argparse
import functools
import json

import confirm_benchmark as suite
import family_timing
import field_benchmark as field
import field_report
import number_benchmark as numbers
import number_inputs
import numpy as np
import practical_report as paired
import structure
from boundary_count import EXACT
from boundary_report import export
from confirm_benchmark import (
    CONTROL,
    DIR,
    GROUP,
    JOBS,
    OPS,
    TEST,
    VALIDATE,
    check_frozen,
    paths,
    profiles,
)
from energy import digest
from language_benchmark import check_inputs
from language_report import independent_counts, read_predictions
from profiles import PROFILES, ROOT
from query_report import stats
from transfer_report import distribution

REPORT = ROOT / "docs/confirm.json"
PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
PAIRS = (
    ("next_fast", "routed_fast"),
    ("next_balanced", "routed_balanced"),
    ("residual", "routed_balanced"),
    ("next_balanced", "residual"),
    ("next_balanced", "next_fast"),
    ("blocks", "next_fast"),
    ("blocks", "next_balanced"),
    ("hybrid", "next_balanced"),
    ("next_fast", "bytes4"),
    ("next_balanced", "chars4"),
)
STUDY = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))
PRIMARY = ("prior_fast", "prior_balanced", *OPS[:-2])


@functools.cache
def hashes():
    return field.check_frozen()["parameters"]


@functools.cache
def layout(group):
    texts = [s for path in paths(group) for s in json.loads(path.read_bytes())]
    b = np.array([len(t.encode()) for t in texts])
    c = np.array(list(map(len, texts)))
    # Only a candidate for the old all-digit shortcut can be rerouted.
    possible = np.array(
        [
            t[0] in "0123456789"
            and t[-1] in "0123456789"
            and (n > 2048 or (t.isascii() and t.isdigit()))
            for t, n in zip(texts, b, strict=True)
        ]
    )
    return b, c, possible


def control(group, i, files):
    family = PROFILES[i][0]
    tables = hashes()[family]
    if group in (GROUP, structure.GROUP, "numbers"):
        src = {
            GROUP: DIR,
            structure.GROUP: structure.DIR,
            "numbers": number_inputs.DIR,
        }[group]
        y = np.fromfile(src / f"truth-{i}.bin", "<u4").astype(np.int64)
        subdir, methods = {
            GROUP: ("previous", CONTROL),
            structure.GROUP: ("field", field.OPS),
            "numbers": ("before", numbers.BEFORE),
        }[group]
        old = read_predictions(
            src / subdir / f"{group}-{i}.bin", methods, tables, files, len(y)
        )
        previous = dict(zip(methods, old.astype(np.int64), strict=True))
    else:
        y, previous = field_report.reference(group, i, tables, files)
    return y, {mode: previous["new_" + mode] for mode in ("fast", "balanced")}


def reference(group, i, sha, files):
    y, previous = control(group, i, files)
    matrix = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, matrix.astype(np.int64), strict=True))
    b, c, possible = layout(group)
    assert (matrix <= b).all()
    equal = np.testing.assert_array_equal
    equal(p["bytes4"], (b + 3) // 4)
    equal(p["chars4"], (c + 3) // 4)
    small = b <= 2048
    equal(p["next_fast"][small], p["full_pair"][small])
    equal(p["next_balanced"], p["word"])
    equal(p["next_balanced"], p["mask"])
    equal(
        p["hybrid"], np.where((b <= 128) | (b >= 8192), p["next_balanced"], p["blocks"])
    )
    for limit in (96, 128):
        expected = np.where(
            (b <= limit) | (b >= 8192), p["next_balanced"], p["full_pair"]
        )
        equal(p[f"limit{limit}"], expected)
    for mode, old in previous.items():
        new = p["routed_" + mode]
        if i in (16, 22):
            equal(new[~possible], old[~possible])
        else:
            equal(new, old)
        p["prior_" + mode] = old
    if group == "numbers":
        after = read_predictions(
            number_inputs.DIR / "after" / f"numbers-{i}.bin",
            numbers.AFTER,
            numbers.tables(i),
            files,
            len(y),
        )
        for j, op in enumerate(("routed_fast", "routed_balanced")):
            equal(after[j], p[op])
        equal(y, after[-1])
    return y, p


def categories(group):
    if group == "numbers":
        names = [k for k, _ in number_inputs.samples()]
        return {k: np.asarray(names) == k for k in sorted(set(names))}, []
    source = TEST if group == GROUP else structure.SOURCE
    meta = json.loads((source / "groups.json").read_bytes())
    kinds = np.asarray([k for _, k, _ in meta])
    parts = {k: kinds == k for k in sorted(set(kinds))}
    strata = []
    if group == GROUP:
        names = np.array([k.split("_")[0] for k in kinds])
        ids = np.asarray([j for _, _, j in meta])
        assert set(names) == {"math", "api", "emoji"}
        for key in sorted(set(names)):
            mask = names == key
            _, rows = np.unique(ids[mask], return_inverse=True)
            strata.append((mask, rows))
            parts[key] = mask
    return parts, strata


def paired_check(y, p, strata):
    z = paired.bootstrap(y, [p[k] for k in STUDY], strata)
    draws = dict(zip(STUDY, z, strict=True))
    differences = {}
    for a, b in PAIRS:
        d = abs(p[a] - y) - abs(p[b] - y)
        differences[a + "_minus_" + b] = {
            "point_pp": round(float((100 * d.sum(axis=1) / y.sum(axis=1)).mean()), 5),
            "ci95_pp": paired.interval(draws[a] - draws[b]),
            "closer": int((d < 0).sum()),
            "equal": int((d == 0).sum()),
            "further": int((d > 0).sum()),
        }
    return {
        "seed": paired.SEED,
        "repeats": paired.REPEATS,
        "source_rows": sum(int(j.max() + 1) for _, j in strata),
        "differences": differences,
    }


def breakdown(b, y, p, use):
    return {
        "texts": int(use.sum()),
        "bytes": int(b[use].sum()),
        "median_bytes": float(np.median(b[use])),
        "mean_tokens": round(float(y[:, use].mean()), 3),
        "methods": {op: stats(y[:, use], row[:, use]) for op, row in p.items()},
    }


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    rows = [reference(group, i, tables[i], files) for i in ids]
    y = np.stack([a for a, _ in rows])
    p = {k: np.stack([v[k] for _, v in rows]) for k in PRIMARY}
    b = layout(group)[0]
    out = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "pairs": int(y.size),
        "methods": {k: stats(y, v) for k, v in p.items()},
        "families": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(row[k] - t).sum()) / float(t.sum()), 5)
                for k in PRIMARY
            }
            for i, (t, row) in zip(ids, rows, strict=True)
        },
    }
    if group in (GROUP, structure.GROUP):
        src, folder = (
            (TEST, DIR) if group == GROUP else (structure.SOURCE, structure.DIR)
        )
        if group == structure.GROUP:
            check_inputs(src, structure.PINNED)
        raw = np.loadtxt(src / "labels.tsv", dtype=np.int64)
        truth, independent = independent_counts(raw, src, folder)
        np.testing.assert_array_equal(truth, raw)
        np.testing.assert_array_equal(truth[:, EXACT].T, y)
        out["independent"] = independent
    if group in (GROUP, structure.GROUP, "numbers"):
        parts, strata = categories(group)
        out["groups"] = {k: breakdown(b, y, p, v) for k, v in parts.items()}
        if group == GROUP:
            out["paired"] = paired_check(y, p, strata)
            out["tails"] = {
                k: distribution(y.ravel(), row.ravel()) for k, row in p.items()
            }
    print(
        group, {k: round(t["wape"], 3) for k, t in out["methods"].items()}, flush=True
    )
    return out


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
