"""Retrospective lower bound on absolute error given length alone.

Within each group of equal lengths, subtract the smaller half of the
counts from the larger half. This gives the minimum possible sum of
absolute deviations. Compute no fitted rule and retain only aggregates.
"""

import argparse
import json
from statistics import fmean

import numpy as np
from boundary_count import EXACT
from boundary_report import export
from energy import BASE, digest
from language_report import independent_counts
from profiles import PROFILES, ROOT
from world_benchmark import paths
from world_report import inputs

REPORT = ROOT / "docs/length-bound.json"


def bounds(feature, y):
    index, counts = np.unique(feature, return_inverse=True, return_counts=True)[1:]
    sizes = counts.repeat(counts)
    positions = np.arange(len(index)) - (counts.cumsum() - counts).repeat(counts)
    signs = np.sign(2 * positions + 1 - sizes)
    rows = []
    assert np.array_equal(np.bincount(index), counts)
    for i in EXACT:
        t = y[:, i].astype(np.int64)
        order = np.lexsort((t, index))
        gap = int(t[order] @ signs)
        assert 0 <= gap <= t.sum()
        rows.append(100 * gap / t.sum())
    return {
        "lengths": len(counts),
        "rows_in_collisions": int((sizes > 1).sum()),
        "minimum_wape": round(fmean(rows), 4),
        "by_family": dict(
            zip(
                (PROFILES[i][0] for i in EXACT), np.round(rows, 4).tolist(), strict=True
            )
        ),
    }


def summarize(files, truth):
    texts = [s for file in files for s in json.loads(file.read_bytes())]
    b = np.asarray([len(s.encode()) for s in texts], dtype=np.int64)
    c = np.asarray(list(map(len, texts)), dtype=np.int64)
    assert len(truth) == len(texts) and b.max() < 2**31
    row = {"documents": len(texts), "files": {p.name: digest(p) for p in files}}
    for name, key in (("bytes", b), ("scalars", c), ("both", (b << 32) | c)):
        m = bounds(key, truth)
        if name != "both":
            scores = []
            for i in EXACT:
                t = truth[:, i]
                q = 100 * abs((key + 3) // 4 - t).sum() / t.sum()
                assert round(q, 4) >= m["by_family"][PROFILES[i][0]]
                scores.append(q)
            m["divide_by_four_wape"] = round(fmean(scores), 4)
        row[name] = m
    assert row["both"]["minimum_wape"] <= min(
        row[k]["minimum_wape"] for k in ("bytes", "scalars")
    )
    return row


def report():
    result = {"reference": BASE, "groups": {}}
    for group in ("development", "panel", "flores", "paragraphs"):
        labels, _, _, check = inputs(group)
        if check:
            labels, _ = independent_counts(labels, *check)
        result["groups"][group] = summarize(paths(group), labels)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    export(REPORT, report(), args.check)
