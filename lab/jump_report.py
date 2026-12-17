"""Verify the exact traversal and report the trade-offs from tags and small windows."""

import argparse
import json

import family_timing
import jump_benchmark as suite
import numpy as np
import query_benchmark as old
import query_report as earlier
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from jump_benchmark import (
    CAPS,
    CONTROLS,
    DIR,
    GROUPS,
    JOBS,
    OPS,
    SAMPLES,
    paths,
    profiles,
    weights,
)
from language_report import read_predictions
from profiles import BASE, PROFILES, ROOT

REPORT = ROOT / "docs/windows.json"
VALIDATE = DIR / "validation.json"


def reference(group, i, sha, files):
    y, previous = earlier.reference(group, i, old.weights(i), files)
    data = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y)).astype(
        np.int64
    )
    rows = dict(zip(OPS, data, strict=True))
    for name in CONTROLS:
        np.testing.assert_array_equal(rows[name], previous[name])
    np.testing.assert_array_equal(rows["jump"], rows["query_pieces"])
    np.testing.assert_array_equal(rows["jump160"], rows["through160"])
    sizes, _, _ = earlier.layout(group)
    assert (data <= sizes).all()
    for key, mask in (
        ("middle", sizes <= 512),
        ("restore", (sizes <= 512) | (sizes >= 8192)),
    ):
        np.testing.assert_array_equal(rows[key][mask], rows["partial"][mask])
    np.testing.assert_array_equal(
        rows["middle"][sizes < 8192], rows["restore"][sizes < 8192]
    )
    for n in (48, 96, 160):
        use = (sizes <= n) & (PROFILES[i][0] != "mistral-legacy")
        np.testing.assert_array_equal(
            rows[f"word{n}"], np.where(use, rows["query_pieces"], rows["restore"])
        )
    np.testing.assert_array_equal(
        rows["jump_fast"], np.where(sizes <= 160, rows["jump"], rows["query_fast"])
    )
    for n, k in zip(CAPS, SAMPLES, strict=True):
        current = sizes <= n
        np.testing.assert_array_equal(rows[k][current], rows["jump"][current])
    return y, rows


def scores(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    results = [reference(group, i, hashes[i], files) for i in ids]
    y = np.stack([pair[0] for pair in results])
    pred = {k: np.stack([r[k] for _, r in results]) for k in OPS}
    methods = {k: earlier.stats(y, x) for k, x in pred.items()}
    diff = abs(pred["jump"] - pred["tagged"])
    print(group, {n: m["wape"] for n, m in methods.items()}, flush=True)
    return {
        "inputs": files,
        "families": [PROFILES[i][0] for i in ids],
        "texts": y.shape[1],
        "pairs": int(y.size),
        "different_with_tags": int((diff > 0).sum()),
        "largest_change_with_tags": int(diff.max()),
        "methods": methods,
        "wape_per_family": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(row - t).sum()) / float(t.sum()), 5)
                for k, row in rows.items()
            }
            for i, (t, rows) in zip(ids, results, strict=True)
        },
    }


def report(validation):
    frozen = old.check_frozen()
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "query_executable": frozen["executable"],
        "parameters": {PROFILES[i][0]: v for i, v in hashes.items()},
        "validation": {group: scores(group, hashes) for group in GROUPS},
    }
    if not validation:
        assert data == json.loads(VALIDATE.read_bytes())
        data.update(family_timing.measure(suite, JOBS, hashes, reference))
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    first = args.stage == "validation"
    export(VALIDATE if first else REPORT, report(first), args.check)
