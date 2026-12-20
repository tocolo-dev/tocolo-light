"""Compare the unchanged Pair128 scorer with two fixed sets of coefficients."""

import argparse
import json
from statistics import median

import balance_inputs as inputs
import center
import numpy as np
import pair_check
import stand
import stand_run
from build import PIN, digest
from cache_lab import HERE, LAB, csv_out, json_out
from evaluate import verify
from labels import EXACT, oracle
from study import Study

ROOT = LAB / "balance"
STUDY = Study(
    ROOT,
    pair_check.EXE,
    inputs.GROUPS,
    (
        "regular",
        "compact",
        "sampled",
        "pair128",
        "segmented",
        "recentered",
        "bytes4",
        "half",
        "chars4",
    ),
    inputs.path,
    (
        "pair128",
        "recentered",
        "half",
        "segmented",
        "compact",
        "sampled",
        "bytes4",
        "chars4",
    ),
    repeat=1,
)


def signature():
    verify()
    stand.assemble(True)
    center.assemble(check=True)
    return {
        "reference": PIN,
        "binary": digest(STUDY.exe),
        "methods": list(STUDY.methods),
        "groups": list(STUDY.groups),
        "files": [digest(inputs.path(g)) for g in STUDY.groups],
        "keys": [digest(inputs.path(g, True)) for g in STUDY.groups],
        "original": digest(HERE / "plain_packs.json"),
        "calibrated": digest(HERE / "center_packs.json"),
        "compact": digest(HERE / "compact_packs.json"),
        "segmented": digest(HERE.parent / "climb/segment_packs.json"),
    }


def score(spec):
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == spec
    else:
        json_out(manifest, spec)
    files = [inputs.path(g) for g in STUDY.groups]
    panels = [json.loads(p.read_bytes()) for p in files]
    edges = np.cumsum([0, *map(len, panels)])
    texts = [t for panel in panels for t in panel]
    layout = stand_run.plan(texts)
    smaller = stand_run.plan(texts, limit=2048)
    n = layout[0]
    chars = np.array(list(map(len, texts)))
    for g, a, b in zip(STUDY.groups, edges[:-1], edges[1:], strict=True):
        assert np.all((n[a:b] > 512) == (g in inputs.LARGE))
    for i in EXACT:
        path = ROOT / f"{i}.npz"
        if path.exists():
            with np.load(path) as raw:
                data = dict(raw)
        else:
            teacher = oracle(i)
            truth = np.array([teacher(t) for t in texts], np.int64)
            del teacher
            data = dict(y=truth, edges=edges, **STUDY.predict(files, i))
        np.testing.assert_array_equal(data["edges"], edges)
        np.testing.assert_array_equal(data["regular"], data["y"])
        assert set(data["fallback"]) <= {0, 1}
        exact = data["fallback"] == 1
        np.testing.assert_array_equal(data["sampled"][exact], data["y"][exact])
        np.testing.assert_array_equal(data["bytes4"], (n + 3) // 4)
        np.testing.assert_array_equal(data["chars4"], (chars + 3) // 4)
        stand_run.independent(layout, i, "plain128", data["pair128"])
        stand_run.independent(smaller, i, "plain128", data["half"])
        np.testing.assert_array_equal(
            data["half"][n <= 2055], data["pair128"][n <= 2055]
        )
        stand_run.independent(
            layout, i, "plain128", data["recentered"], center.pack(i).read_bytes()[8:]
        )
        if not path.exists():
            np.savez(path, **data)
        print("verified", i, len(n), int(exact.sum()), flush=True)


def summary():
    """Give each long panel and each tokenizer equal weight in the decision."""
    STUDY.errors()
    STUDY.sources()
    cells = [STUDY.answers(i, g) for g in inputs.LARGE for i in EXACT]
    rows = []
    for k in STUDY.methods:
        biases, errors = [], []
        under = n = 0
        for panel in cells:
            y = panel["y"]
            delta = panel[k] - y
            biases.append(100 * abs(int(delta.sum())) / int(y.sum()))
            errors.append(100 * int(np.abs(delta).sum()) / int(y.sum()))
            under += int(np.sum((y >= 20) & (10 * delta < -y)))
            n += int((y >= 20).sum())
        rows.append(
            {
                "method": k,
                "cells": len(cells),
                "passed": sum(error <= 5 for error in errors),
                "mean_wape": round(sum(errors) / len(errors), 6),
                "worst_wape": round(max(errors), 6),
                "median_abs_bias": round(median(biases), 6),
                "n20": n,
                "under10": under,
                "under10_pct": round(100 * under / n, 6),
            }
        )
    csv_out("balance_summary.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("score", "first", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    op = ap.parse_args().op
    spec = signature()
    if op == "score":
        score(spec)
        summary()
    else:
        if op == "report":
            summary()
        STUDY.run(False, op == "report", spec)
