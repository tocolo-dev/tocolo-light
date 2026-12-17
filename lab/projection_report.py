"""Check projected addresses, held-constant estimators and measured counts."""

import argparse
import functools
import json

import family_timing
import numpy as np
import projection_benchmark as suite
import quad_report as prior
from boundary_fit import windows
from boundary_labels import OUT
from boundary_report import export
from energy import digest
from han_report import accuracy
from language_report import read_predictions
from profiles import PROFILES, ROOT
from projection_benchmark import (
    DIR,
    GROUPS,
    JOBS,
    OPS,
    REPRESENTATIVE,
    VIEWS,
    check_frozen,
    paths,
)
from projection_fit import LAYOUTS, address

SCORES = DIR / "validation.json"
REPORT = ROOT / "docs/projection.json"


@functools.cache
def controls():
    return suite.quad.check_frozen()["parameters"]


def reference(group, i, sha, files):
    y, old = prior.reference(group, i, controls()[PROFILES[i][0]], files)
    pred = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    assert (pred <= prior.layout(group)[1]).all()
    p = dict(zip(OPS, pred.astype(np.int64), strict=True))
    for name in ("direct4", "next_fast", "next_balanced"):
        np.testing.assert_array_equal(p[name], old[name])
    return y, p


def audit(group, rows):
    texts, b = prior.layout(group)
    selected = [
        j
        for j, s in enumerate(texts)
        if b[j] <= 4096 and len(set(s)) > 1 and not (s.isascii() and s.isdigit())
    ]
    if not selected:
        return 0
    words, n, ptr = windows([texts[j].encode() for j in selected], 2)
    for layout, args in LAYOUTS.items():
        keys = address(words, *args)
        for i, (_, p) in zip(REPRESENTATIVE, rows, strict=True):
            name = PROFILES[i][0]
            table = np.memmap(OUT / f"view-{layout}-{name}.bin", dtype="u1", mode="r")
            total = np.add.reduceat(table[keys].astype(np.int64) - 64, ptr[:-1])
            expected = np.clip((total + 32) >> 6, 1, n)
            np.testing.assert_array_equal(expected, p[layout][selected])
    return len(selected) * len(REPRESENTATIVE)


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    rows = [reference(group, i, tables[i], files) for i in REPRESENTATIVE]
    y = np.stack([t for t, _ in rows])
    p = {k: np.stack([r[k] for _, r in rows]) for k in OPS}
    b = prior.layout(group)[1]
    result = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "reconstructed_per_layout": audit(group, rows),
        "methods": {k: accuracy(y, z) for k, z in p.items()},
        "families": {
            PROFILES[i][0]: {
                k: round(float(100 * abs(z[k] - t).sum() / t.sum()), 5) for k in OPS
            }
            for i, (t, z) in zip(REPRESENTATIVE, rows, strict=True)
        },
    }
    print(
        group,
        {k: round(v["wape"], 3) for k, v in result["methods"].items()},
        flush=True,
    )
    return result


def report(timed):
    assert tuple(LAYOUTS) == VIEWS
    snap = check_frozen()
    tables = {i: snap["parameters"][PROFILES[i][0]] for i in REPRESENTATIVE}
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
        raise RuntimeError("Run with validation enabled")
    timed = args.stage == "report"
    export(REPORT if timed else SCORES, report(timed), args.check)
