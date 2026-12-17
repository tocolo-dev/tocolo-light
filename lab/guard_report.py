"""Check each route decision, segmentation and final count against separate controls."""

import argparse
import functools
import json

import family_timing
import guard_benchmark as suite
import numpy as np
import policy_report
import practical_report as paired
from boundary_report import export
from energy import digest
from guard_benchmark import (
    ALTERNATIVES,
    CONTROLS,
    DIR,
    EXACT,
    GROUPS,
    JOBS,
    OPS,
    PIECES,
    SOURCE,
    VALIDATE,
    check_frozen,
    layout,
    partfile,
    paths,
)
from guard_references import select
from han_report import accuracy
from language_report import independent_counts, read_predictions
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/guard.json"
equal = np.testing.assert_array_equal


@functools.cache
def script(group):
    texts, sizes, _, _, _ = layout(group)
    if group in GROUPS:
        source = json.loads((DIR / "inputs.json").read_bytes())
        assert texts == [
            s for s, keep in zip(source, select(group), strict=True) if keep
        ]

    def enough(s, n):
        if n > 4096:
            return True
        return 4 * sum("\u4e00" <= c < "\ua000" for c in s) >= n

    return np.array([enough(s, n) for s, n in zip(texts, sizes, strict=True)])


@functools.cache
def fragments(group):
    file = partfile(group)
    assert json.loads(file.read_bytes()) == layout(group)[3]
    return {file.name: digest(file)}


def reference(group, i, sha, files):
    if group in GROUPS:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)[select(group)]
        old = {}
    else:
        y, old = policy_report.reference(group, i, sha, files)
    pred = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, pred.astype(np.int64), strict=True))
    texts, sizes, flags, pieces, split = layout(group)
    b = np.array(sizes)
    for k, z in p.items():
        if k in old:
            equal(z, old[k])
        if k in ("possible", "route_fast", "route_balanced"):
            assert np.isin(z, (1, 2)).all()
        else:
            assert (z <= b).all()
    equal(p["bytes4"], (b + 3) // 4)
    equal(p["chars4"], (np.fromiter(map(len, texts), dtype=np.int64) + 3) // 4)
    equal(p["possible"], np.array(flags, dtype=np.int64) + 1)
    route = p["route_balanced"] == 2
    disagree = abs(p["policy_detailed"] - p["sparse"]) > 2 + p["sparse"] // 8
    veto = route & (b <= 4096) & disagree
    equal(p["consensus"], np.where(veto, p["dense"], p["policy_detailed"]))
    if pieces:
        raw = read_predictions(
            DIR / f"parts-{group}-{i}.bin", PIECES, sha, fragments(group), len(pieces)
        )
        prices = dict(zip(PIECES, raw.astype(np.int64), strict=True))
    for cap, tag, base, anchor in (
        (2048, "_fast", "sparse", "policy_fast"),
        (4096, "", "dense", "policy_detailed"),
    ):
        coverage = np.where((b <= cap) & ~script(group), p[base], p[anchor])
        equal(p["coverage" + tag], coverage)
        expected = np.where((b <= cap) & np.array(flags), p[base], coverage)
        if not tag:
            equal(p["veto"], expected)
        for j, ids in split.items():
            if sizes[j] <= cap:
                expected[j] = prices[base][ids].sum()
        equal(p["split" + tag], expected)
        equal(p["split" + tag + "_cached"], expected)
    special = (route & script(group)) | np.asarray(flags)
    equal(p["adaptive"], np.where(special, p["split"], p["selective"]))
    return y, p


def scores(y, z):
    v = accuracy(y, z)
    miss = z - y
    v.update(
        largest_under=int(max(0, -miss.min())),
        largest_over=int(max(0, miss.max())),
        over_20_pct=int(((5 * abs(miss) > y) & (y >= 20)).sum()),
        over_50_pct=int(((2 * abs(miss) > y) & (y >= 20)).sum()),
    )
    return v


def differences(y, p, keys, ids):
    strata = []
    for k in sorted(set(keys)):
        use = keys == k
        _, labels = np.unique(ids[use], return_inverse=True)
        strata.append((use, labels))
    boots = paired.bootstrap(y, list(p.values()), strata)
    trials = dict(zip(p, boots, strict=True))
    out = {}
    for a, b in (
        ("coverage", "policy_detailed"),
        ("consensus", "policy_detailed"),
        ("veto", "coverage"),
        ("split", "veto"),
        ("split", "policy_detailed"),
        ("split", "next_balanced"),
        ("split_fast", "policy_fast"),
        ("split_fast", "next_fast"),
        ("adaptive", "selective"),
        ("adaptive", "split"),
    ):
        delta = abs(y - p[a]) - abs(y - p[b])
        rates = delta.sum(axis=1) / y.sum(axis=1)
        out[f"{a}_minus_{b}"] = {
            "point_pp": round(100 * float(rates.mean()), 5),
            "ci95_pp": paired.interval(trials[a] - trials[b]),
            "families_improved": int((rates < 0).sum()),
            "closer": int((delta < 0).sum()),
            "further": int((delta > 0).sum()),
        }
    return {"seed": paired.SEED, "repeats": paired.REPEATS, "differences": out}


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    rows = [reference(group, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in rows])
    pred = {k: np.stack([p[k] for _, p in rows]) for k in (*CONTROLS, *ALTERNATIVES)}
    _, b, possible, pieces, split = layout(group)
    route = rows[0][1]["route_balanced"] == 2
    for _, p in rows:
        equal(route, p["route_balanced"] == 2)

    def subset(use):
        return {
            "texts": int(use.sum()),
            "selected": int((route & use).sum()),
            "coverage_rejected": int((route & ~script(group) & use).sum()),
            "possible": int((np.array(possible) & use).sum()),
            "split": int(sum(bool(use[j]) for j in split)),
            "methods": {k: scores(y[:, use], z[:, use]) for k, z in pred.items()},
        }

    z = subset(np.ones(len(b), dtype=bool))
    z["fragments"] = len(pieces)
    if group in GROUPS:
        meta = json.loads((SOURCE / "groups.json").read_bytes())
        kept = [
            (k, i) for (_, k, i), keep in zip(meta, select(group), strict=True) if keep
        ]
        names = np.asarray(
            [k.split("_")[0] if group == "separators" else group for k, _ in kept]
        )
        ids = np.asarray([i for _, i in kept])
        z["paired"] = differences(y, pred, names, ids)
        if group == "separators":
            z["formats"] = {k: subset(names == k) for k in sorted(set(names))}
            lengths = np.asarray([int(k.split("_")[1]) for k, _ in kept])
            z["lengths"] = {str(n): subset(lengths == n) for n in sorted(set(lengths))}
        z["by_family"] = {
            PROFILES[i][0]: {
                k: round(float(100 * abs(v[k] - t).sum() / t.sum()), 5) for k in pred
            }
            for i, (t, v) in zip(EXACT, rows, strict=True)
        }
    print(
        group,
        z["split"],
        {k: round(m["wape"], 3) for k, m in z["methods"].items()},
        flush=True,
    )
    return z, y


def report(stage):
    result = check_frozen()
    tables = {i: result["parameters"][PROFILES[i][0]] for i in EXACT}
    result["validation"] = {g: panel(g, tables)[0] for g in VALIDATE}
    if stage != "validation":
        assert result == json.loads(PRIOR.read_bytes())
        raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, result["independent_counts"] = independent_counts(raw, SOURCE, DIR)
        equal(raw, truth)
        masks = np.array([select(g) for g in GROUPS])
        assert (masks.sum(axis=0) == 1).all()
        for g, use in zip(GROUPS, masks, strict=True):
            result[g], y = panel(g, tables)
            equal(y, truth[use][:, EXACT].T)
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
        raise RuntimeError("Run with validation enabled")
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
