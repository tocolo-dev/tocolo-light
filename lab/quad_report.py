"""Audit the cheap scans against their integer training layout and earlier counts."""

import argparse
import functools
import json

import confirm_report
import document_report
import family_timing
import four_fit
import numpy as np
import quad_benchmark as suite
from boundary_count import EXACT
from boundary_fit import hash32, windows
from boundary_labels import OUT
from boundary_report import export
from energy import digest
from language_report import read_predictions
from profiles import PROFILES, ROOT
from quad_benchmark import DIR, GROUPS, JOBS, OPS, check_frozen, paths
from quad_fit import contexts
from query_report import stats
from six_fit import hash6

SCORES = DIR / "validation.json"
REPORT = ROOT / "docs/quad.json"


@functools.cache
def earlier():
    return suite.docs.check_frozen()


@functools.cache
def layout(group):
    texts = [s for file in paths(group) for s in json.loads(file.read_bytes())]
    return texts, np.array([len(s.encode()) for s in texts])


def reference(group, i, sha, files):
    family = PROFILES[i][0]
    if group == "documents":
        y, old = document_report.reference(
            group, i, earlier()["parameters"][family], files
        )
    else:
        y, old = confirm_report.reference(
            group, i, earlier()["previous_parameters"][family], files
        )
    data = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, data.astype(np.int64), strict=True))
    b = layout(group)[1]
    assert (data <= b).all()
    for key in ("bytes4", "chars4", "next_fast", "next_balanced", "blocks"):
        if key in old:
            np.testing.assert_array_equal(p[key], old[key])
    for low, high in (("direct2", "direct4"), ("quad2", "quad4")):
        np.testing.assert_array_equal(p[low][b <= 2048], p[high][b <= 2048])
    np.testing.assert_array_equal(
        p["through128"], np.where(b <= 128, p["blocks"], p["direct4"])
    )
    return y, p


def audit(group, rows):
    # Reconstruct every short ordinary input using the fitting layout.
    # Run shortcuts, digit formulas and sampled rows are separate policies.
    texts, b = layout(group)
    ids = [
        j
        for j, s in enumerate(texts)
        if b[j] <= 2048 and len(set(s)) > 1 and not (s.isascii() and s.isdigit())
    ]
    raw = [texts[j].encode() for j in ids]
    words, n, ptr = four_fit.blocks(raw)
    keys = four_fit.LAYOUTS["mini"].index(words)
    patches = hash32(words) >> 12
    wide = contexts(words, ptr)
    h = hash6(wide)
    addr = h >> 43
    tag = (h >> 35).astype("u1")
    pairs, n2, p2 = windows(raw, 2)
    triples, n3, p3 = windows(raw, 3)
    np.testing.assert_array_equal(n, n2)
    np.testing.assert_array_equal(n, n3)

    for i, (_, p) in zip(EXACT, rows, strict=True):
        family = PROFILES[i][0]

        def load(name, family=family):
            return np.fromfile(OUT / f"quick-{name}-{family}.bin", "u1")

        def check(name, rate, q=ptr, bias=40, p=p):
            totals = np.add.reduceat(rate.astype(np.int64), q[:-1]) + bias
            expected = np.clip((totals + 32) >> 6, 1, n)
            np.testing.assert_array_equal(expected, p[name][ids])

        check("direct2", load("direct")[pairs & 0xFFFFFF].astype(np.int32) - 64, p2, 0)
        check("stride", load("stride")[triples >> 8].astype(np.int32) - 64, p3)
        for key in ("patch", "flank", "quad"):
            a = load(key)
            score = a[keys].astype(np.int32) - 32
            cur = 1 << 20
            if key != "flank":
                score += 2 * a[cur + patches].view("i1").astype(np.int32)
                cur += 1 << 20
            if key != "patch":
                slots = a[cur:].reshape(-1, 2)
                score += np.where(slots[addr, 0] == tag, slots[addr, 1].view("i1"), 0)
            check("quad2" if key == "quad" else key, score)
    return len(ids) * len(EXACT)


def panel(g, tables):
    files = {path.name: digest(path) for path in paths(g)}
    rows = [reference(g, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in rows])
    b = layout(g)[1]
    p = {k: np.stack([z[k] for _, z in rows]) for k in OPS}
    entry = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "methods": {k: stats(y, z) for k, z in p.items()},
        "families": {
            PROFILES[i][0]: {
                k: round(float(100 * abs(z[k] - t).sum() / t.sum()), 5) for k in OPS
            }
            for i, (t, z) in zip(EXACT, rows, strict=True)
        },
    }
    if g in ("field", "confirm", "practical"):
        entry["reconstructed_pairs"] = audit(g, rows)
    print(g, {k: round(v["wape"], 3) for k, v in entry["methods"].items()}, flush=True)
    return entry


def report(timed):
    snap = check_frozen()
    tables = {i: snap["parameters"][PROFILES[i][0]] for i in EXACT}
    snap["validation"] = {g: panel(g, tables) for g in GROUPS}
    if timed:
        assert snap == json.loads(SCORES.read_bytes())
        snap.update(family_timing.measure(suite, JOBS, tables, reference))
        assert snap["timing_protocol"]["executable"] == snap["executable"]
    return snap


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    timed = args.stage == "report"
    export(REPORT if timed else SCORES, report(timed), args.check)
