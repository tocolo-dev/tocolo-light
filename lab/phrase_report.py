"""Audit the interval scores and replay the controls on disjoint short texts."""

import argparse
import functools
import json

import family_timing
import guard_report as old
import numpy as np
import phrase_benchmark as suite
import phrase_fit as fit
import practical_report as paired
from boundary_report import export
from energy import digest
from language_report import independent_counts, read_predictions
from phrase_benchmark import (
    AUDIT,
    CONTROLS,
    DIR,
    EXACT,
    GROUPS,
    JOBS,
    OPS,
    SOURCE,
    VALIDATE,
)
from phrase_references import select
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/phrases.json"
equal = np.testing.assert_array_equal


@functools.cache
def previous():
    return json.loads(suite.previous.FROZEN.read_bytes())["parameters"]


@functools.cache
def model(i):
    coeff = np.fromfile(fit.path(i, "coefficients"), dtype="<i2").reshape(
        3, fit.DIM + 1
    )
    collapsed = np.fromfile(fit.path(i, "folded"), dtype="<i2")
    assert len(collapsed) == fit.DIM + 1
    return fit.unpack_data(i), coeff.tolist(), collapsed.tolist()


@functools.cache
def details(g):
    texts = [s for f in suite.paths(g) for s in json.loads(f.read_bytes())]
    if g in GROUPS:
        source = json.loads((DIR / "inputs.json").read_bytes())
        assert texts == [t for t, use in zip(source, select(g), strict=True) if use]
    if g in AUDIT:
        assert texts == suite.layout(g)[0]
    return (
        np.array([len(s.encode()) for s in texts]),
        np.array(list(map(len, texts))),
        np.array([s.isascii() for s in texts]),
        np.array([len(s) <= 512 and suite.short_candidate(s) for s in texts]),
    )


def audit(g, i, sha, p):
    texts, plain, splits, pieces = suite.layout(g)
    if pieces:
        file = suite.partfile(g)
        assert json.loads(file.read_bytes()) == list(pieces)
        raw = read_predictions(
            DIR / f"parts-{g}-{i}.bin",
            ("dense",),
            sha,
            {file.name: digest(file)},
            len(pieces),
        )
        costs = raw[0].tolist()
    dictionary, theta, collapsed = model(i)

    @functools.lru_cache(maxsize=512)
    def phrase(text):
        x = fit.features(text, dictionary)
        assert x is not None and suite.eligible(text)
        limit = len(text.encode())
        answers = []
        for n, row in zip(fit.WIDTHS, theta, strict=True):
            values = x.copy()
            values[n + 11 : 15] = [0] * (4 - n)
            total = sum(a * b for a, b in zip(values + [1], row, strict=True))
            answers.append(min(limit, max(1, (total + 2048) // 4096)))
        fixed = [x[0], x[1], 0, x[3] + sum(x[12:15]), 0, *x[5:12], 0, 0, 0, x[15], 1]
        total = sum(a * b for a, b in zip(fixed, collapsed, strict=True))
        answers.append(min(limit, max(1, (total + 2048) // 4096)))
        return answers

    expected = np.tile(p["adaptive"], (4, 1))
    for j in plain:
        expected[:, j] = phrase(texts[j])
    equal(p["uncut"], expected[2])
    for j, parts in splits.items():
        predicted = [0, 0, 0, 0]
        for s, is_byte in parts:
            answers = [costs[pieces[s]]] * 4 if is_byte else phrase(s)
            for k, price in enumerate(answers):
                predicted[k] += price
        expected[:, j] = predicted
    equal(p["folded"], expected[3])
    for n, row in zip(fit.WIDTHS, expected[:3], strict=True):
        equal(row, p[f"phrase{n}"])


def reference(g, i, sha, files):
    prior = previous()[PROFILES[i][0]]
    if g in GROUPS:
        y = np.fromfile(DIR / f"truth-{i}.bin", dtype="<u4").astype(np.int64)[select(g)]
        controls = {}
    else:
        y, controls = old.reference(g, i, prior, files)
    z = read_predictions(DIR / f"{g}-{i}.bin", OPS, sha, files, len(y)).astype(np.int64)
    p = dict(zip(OPS, z, strict=True))
    sizes, chars, ascii_only, short = details(g)
    assert (z <= sizes).all()
    if controls:
        for k in CONTROLS:
            equal(p[k], controls[k])
    equal(p["bytes4"], (sizes + 3) // 4)
    equal(p["chars4"], (chars + 3) // 4)
    equal(p["ending"], p["folded"])
    for cap in (128, 512):
        equal(p[f"phrase{cap}"], np.where(sizes <= cap, p["phrase4"], p["adaptive"]))
        equal(p[f"ending{cap}"], np.where(sizes <= cap, p["folded"], p["adaptive"]))
        equal(
            p[f"brief{cap}"],
            np.where(short & (sizes <= cap), p["folded"], p["selective"]),
        )
    bypass = ascii_only | (sizes < 6) | (sizes > 4096)
    for k in suite.VARIANTS:
        expected = "selective" if k.startswith("brief") else "adaptive"
        equal(p[k][bypass], p[expected][bypass])
    if g in AUDIT:
        audit(g, i, prior, p)
    return y, p


def differences(g, y, z):
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    ids = np.array([j for _, name, j in meta if name == g])
    _, groups = np.unique(ids, return_inverse=True)
    needed = (
        "next_balanced",
        "adaptive",
        "split",
        "phrase2",
        "phrase3",
        "phrase4",
        "uncut",
        "ending",
        "brief512",
        "selective",
    )
    draws = paired.bootstrap(
        y, [z[k] for k in needed], [(np.ones(len(ids), dtype=bool), groups)]
    )
    estimates = dict(zip(needed, draws, strict=True))
    out = {}
    for a, b in (
        ("phrase4", "adaptive"),
        ("phrase4", "next_balanced"),
        ("phrase4", "split"),
        ("phrase2", "adaptive"),
        ("phrase3", "phrase2"),
        ("phrase4", "phrase3"),
        ("phrase4", "uncut"),
        ("ending", "phrase4"),
        ("ending", "adaptive"),
        ("brief512", "selective"),
        ("brief512", "ending"),
    ):
        delta = abs(z[a] - y) - abs(z[b] - y)
        rates = delta.sum(axis=1) / y.sum(axis=1)
        out[f"{a}_minus_{b}"] = {
            "point_pp": round(100 * float(rates.mean()), 5),
            "ci95_pp": paired.interval(estimates[a] - estimates[b]),
            "families_improved": int((rates < 0).sum()),
            "closer": int((delta < 0).sum()),
            "further": int((delta > 0).sum()),
        }
    return {
        "seed": paired.SEED,
        "repeats": paired.REPEATS,
        "clusters": int(groups.max() + 1),
        "differences": out,
    }


def summarize(g, params):
    files = {f.name: digest(f) for f in suite.paths(g)}
    rows = [reference(g, i, params[i], files) for i in EXACT]
    y = np.stack([t for t, _ in rows])
    z = {k: np.stack([p[k] for _, p in rows]) for k in OPS}
    methods = {k: old.scores(y, p) for k, p in z.items()}
    out = {"texts": len(y[0]), "methods": methods}
    if g in AUDIT:
        _, plain, splits, pieces = suite.layout(g)
        out.update(
            eligible=len(plain),
            split=len(splits),
            routed=len(plain | set(splits)),
            distinct_fallbacks=len(pieces),
        )
    if g in GROUPS:
        out["paired"] = differences(g, y, z)
        out["by_family"] = {
            PROFILES[i][0]: {
                k: round(100 * float(abs(p[k] - t).sum() / t.sum()), 5) for k in OPS
            }
            for i, (t, p) in zip(EXACT, rows, strict=True)
        }
    print(g, {k: round(v["wape"], 3) for k, v in methods.items()}, flush=True)
    return out, y


def report(stage):
    data = suite.check_frozen()
    tables = {i: data["parameters"][PROFILES[i][0]] for i in EXACT}
    data["validation"] = {g: summarize(g, tables)[0] for g in VALIDATE}
    if stage != "validation":
        assert data == json.loads(PRIOR.read_bytes())
        target = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, data["independent_counts"] = independent_counts(target, SOURCE, DIR)
        equal(truth, target)
        masks = np.array([select(g) for g in GROUPS])
        assert (masks.sum(axis=0) == 1).all()
        data["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        for g, use in zip(GROUPS, masks, strict=True):
            data[g], y = summarize(g, tables)
            equal(y, truth[use][:, EXACT].T)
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
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
