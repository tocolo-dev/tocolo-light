"""Compare every route with literal substring matches and previous estimates."""

import argparse
import functools
import json

import family_timing
import kana_benchmark as suite
import kana_fit as fit
import numpy as np
import phrase_report as prior
import practical_report as paired
from boundary_report import export
from energy import digest
from guard_report import scores
from kana_benchmark import (
    CONTROLS,
    DIR,
    EXACT,
    GROUPS,
    JOBS,
    OPS,
    SOURCE,
    VALIDATE,
)
from kana_references import select
from language_report import independent_counts, read_predictions
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/kana.json"
equal = np.testing.assert_array_equal


@functools.cache
def parent():
    return json.loads(suite.previous.FROZEN.read_bytes())["parameters"]


@functools.cache
def models(i):
    assert (DIR / "codes.bin").read_bytes() == fit.ALPHABET.encode("utf-16le")
    rates = dict(zip(fit.ALPHABET, fit.path(i, "singles").read_bytes(), strict=True))
    out = []
    for kind in ("observed", "small", "expanded"):
        rows = np.fromfile(fit.path(i, kind), "<u8")
        bits = 15 if kind == "small" else 17
        assert len(rows) == 1 << bits
        words = {}
        for pos in np.flatnonzero(rows):
            amount, key = divmod(int(rows[pos]), 1 << 60)
            assert (
                amount > 0
                and ((key * 0x9E3779B97F4A7C15) % (1 << 64)) >> (64 - bits) == pos
            )
            text = fit.decode(key)
            assert 2 <= len(text) <= 4
            words[text] = amount
        out.append(words)
    return rates, *out


def literal(s, cost, grams, width):
    """Least combined price of any partition into lengths one to width."""
    totals = [0]
    for end, c in enumerate(s, 1):
        price = cost[c]
        best = totals[-1] + price
        for n in range(2, min(width, end) + 1):
            price += cost[s[end - n]]
            discount = grams.get(s[end - n : end], 0)
            best = min(best, totals[end - n] + price - discount)
        totals.append(best)
    return totals[-1]


@functools.cache
def details(g):
    texts, routed, _fragments = suite.layout(g)
    if g in GROUPS:
        all_text = json.loads((DIR / "inputs.json").read_bytes())
        assert texts == [t for t, v in zip(all_text, select(g), strict=True) if v]
    size = np.array([len(s.encode()) for s in texts])
    kana = np.array(
        [j for j in routed if suite.previous.fit.KANA.search(texts[j])], np.int64
    )
    pure = np.array([j for j, parts in routed.items() if len(parts) == 1], np.int64)
    selected = np.array(list(routed), np.int64)
    return size, kana, pure, selected


def audit(g, i, sha, p):
    _texts, routed, fragments = suite.layout(g)
    size, kana, pure, selected = details(g)
    if fragments:
        path = suite.partfile(g)
        assert json.loads(path.read_bytes()) == list(fragments)
        costs = read_predictions(
            DIR / f"parts-{g}-{i}.bin",
            ("selective",),
            sha,
            {path.name: digest(path)},
            len(fragments),
        )[0].tolist()
    single, seen, small, expanded = models(i)
    beta = np.tile(p["selective"], (5, 1))

    @functools.lru_cache(maxsize=256)
    def block(s):
        return (
            sum(single[c] for c in s),
            literal(s, single, expanded, 2),
            literal(s, single, seen, 4),
            literal(s, single, small, 4),
            literal(s, single, expanded, 4),
        )

    for j in selected:
        values = [0] * 5
        for s, byte in routed[j]:
            part = [costs[fragments[s]]] * 5 if byte else block(s)
            values = [a + b for a, b in zip(values, part, strict=True)]
        beta[:, j] = [min(int(size[j]), max(1, value)) for value in values]
    for method, data in zip(
        ("isolated", "pairs", "observed", "small", "expanded"), beta, strict=True
    ):
        equal(p[method], data)
    expected = p["selective"].copy()
    expected[pure] = beta[4, pure]
    equal(p["pure"], expected)
    equal(p["compact"], np.where(size <= 512, beta[4], p["selective"]))
    fallback = p["folded"].copy()
    fallback[kana] = beta[4, kana]
    equal(p["kana"], fallback)


def reference(g, i, sha, files):
    old = parent()[PROFILES[i][0]]
    if g in GROUPS:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)[select(g)]
        anchor = read_predictions(
            DIR / f"old-{g}-{i}.bin", CONTROLS, old, files, len(y)
        )
        controls = dict(zip(CONTROLS, anchor, strict=True))
    else:
        y, controls = prior.reference(g, i, old, files)
    pred = read_predictions(DIR / f"{g}-{i}.bin", OPS, sha, files, len(y)).astype(
        np.int64
    )
    assert (pred <= details(g)[0]).all()
    p = dict(zip(OPS, pred, strict=True))
    for k in CONTROLS:
        equal(p[k], controls[k])
    audit(g, i, old, p)
    return y, p


def differences(g, y, z):
    ids = [
        j
        for _, name, j in json.loads((SOURCE / "groups.json").read_bytes())
        if name == g
    ]
    _, clusters = np.unique(ids, return_inverse=True)
    methods = (
        "selective",
        "folded",
        "observed",
        "small",
        "pure",
        "pairs",
        "expanded",
        "compact",
        "kana",
        "next_balanced",
    )
    v = paired.bootstrap(
        y, [z[k] for k in methods], [(np.ones(len(ids), bool), clusters)]
    )
    draws = dict(zip(methods, v, strict=True))
    result = {}
    for a, b in (
        ("expanded", "selective"),
        ("expanded", "folded"),
        ("expanded", "observed"),
        ("expanded", "pure"),
        ("expanded", "pairs"),
        ("expanded", "small"),
        ("expanded", "compact"),
        ("expanded", "next_balanced"),
        ("kana", "folded"),
    ):
        miss = abs(z[a] - y) - abs(z[b] - y)
        change = miss.sum(1) / y.sum(1)
        result[f"{a}_minus_{b}"] = {
            "point_pp": round(100 * float(change.mean()), 5),
            "ci95_pp": paired.interval(draws[a] - draws[b]),
            "families_improved": int((change < 0).sum()),
            "closer": int((miss < 0).sum()),
            "further": int((miss > 0).sum()),
        }
    return {
        "seed": paired.SEED,
        "repeats": paired.REPEATS,
        "clusters": int(clusters.max() + 1),
        "differences": result,
    }


def summarize(g, tables):
    files = {f.name: digest(f) for f in suite.paths(g)}
    data = [reference(g, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in data])
    z = {k: np.stack([p[k] for _, p in data]) for k in OPS}
    _, kana, pure, selected = details(g)
    out = {
        "texts": len(y[0]),
        "routed": len(selected),
        "pure": len(pure),
        "kana": len(kana),
        "methods": {k: scores(y, p) for k, p in z.items()},
    }
    if g in GROUPS:
        out["paired"] = differences(g, y, z)
        out["by_family"] = {
            PROFILES[i][0]: {
                k: round(100 * float(abs(v - t).sum() / t.sum()), 5)
                for k, v in p.items()
            }
            for i, (t, p) in zip(EXACT, data, strict=True)
        }
    print(g, {k: round(v["wape"], 3) for k, v in out["methods"].items()}, flush=True)
    return out, y


def report(stage):
    data = suite.check_frozen()
    tables = {i: data["parameters"][PROFILES[i][0]] for i in EXACT}
    data["validation"] = {g: summarize(g, tables)[0] for g in VALIDATE}
    if stage != "validation":
        assert data == json.loads(PRIOR.read_bytes())
        labels = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, data["independent_counts"] = independent_counts(labels, SOURCE, DIR)
        equal(truth, labels)
        masks = np.array([select(g) for g in GROUPS])
        assert (masks.sum(axis=0) == 1).all()
        data["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        for g, use in zip(GROUPS, masks, strict=True):
            data[g], observed = summarize(g, tables)
            equal(observed, truth[use][:, EXACT].T)
    if stage == "report":
        assert data == json.loads(SCORES.read_bytes())
        data.update(family_timing.measure(suite, JOBS, tables, reference))
        assert data["executable"] == data["timing_protocol"]["executable"]
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    target = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(target[args.stage], report(args.stage), args.check)
