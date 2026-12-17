"""Verify Rust block and bit projection counts against the actual fitting layouts."""

import argparse
import json

import family_timing
import numpy as np
import query_benchmark as old
import query_report as prior
import stencil_benchmark as suite
from block_fit import combine
from boundary_fit import windows
from boundary_labels import OUT
from boundary_report import export
from delta_fit import base_rates
from energy import digest
from language_fit import phases
from language_report import read_predictions
from profiles import BASE, PROFILES, ROOT
from six_fit import contexts, hash6
from stencil_benchmark import (
    DIR,
    GROUPS,
    JOBS,
    LIMITS,
    MASKS,
    OPS,
    paths,
    profiles,
    weights,
)
from stencil_fit import project
from technical_fit import MIXED

REPORT = ROOT / "docs/stencil.json"
VALIDATE = DIR / "validation.json"


def reference(group, i, sha, files):
    truth, control = prior.reference(group, i, old.weights(i), files)
    data = read_predictions(
        DIR / f"{group}-{i}.bin", OPS, sha, files, len(truth)
    ).astype(np.int64)
    rows = dict(zip(OPS, data, strict=True))
    for k in ("fast", "balanced"):
        np.testing.assert_array_equal(rows[k], control[k])
    sizes, _, _ = prior.layout(group)
    assert (data <= sizes).all()
    small = sizes <= 2048
    np.testing.assert_array_equal(rows["new_fast"][small], rows["full_pair"][small])
    np.testing.assert_array_equal(rows["block_tag"], rows["unroll8"])
    for k in LIMITS:
        expected = np.where(
            (sizes <= k) | (sizes >= 8192), rows["new_balanced"], rows["full_pair"]
        )
        np.testing.assert_array_equal(rows[f"limit{k}"], expected)
    return truth, {
        **rows,
        **{
            k: control[k] for k in ("bytes4", "query_fast", "query_balanced", "partial")
        },
    }


def compare_layout(i, texts, rows):
    # Exclude run-specific paths and sampled rows. Test the actual arrays used
    # to fit the parameters, including partial groups and both padded edges.
    indices = [
        j
        for j, b in enumerate(texts)
        if len(b) <= 2048 and b[0] < 128 and not b.isdigit() and b != b[:1] * len(b)
    ]
    subset = [texts[j] for j in indices]
    words, n, ptr = windows(subset, 2)
    _, _, all_ptr = phases(subset)
    wide = contexts(subset, n, all_ptr)[: ptr[-1]]
    np.testing.assert_array_equal((wide >> 8).astype(np.uint32), words)

    def read(name):
        return (OUT / f"{name}-{PROFILES[i][0]}.bin").read_bytes()

    def check(name, scores, p=ptr):
        totals = np.add.reduceat(scores.astype(np.int64), p[:-1])
        expected = np.clip((totals + 32) >> 6, 1, n)
        np.testing.assert_array_equal(expected, rows[name][indices])

    core = np.frombuffer(read("command-direct"), "u1")
    direct = core[words & 0xFFFFFF].astype(np.int32) - 64
    check("direct", direct)
    fixed = (base_rates(read("technical-corrected"), words) * 64).astype(np.int32)
    check("new_fast", fixed)
    for k in MASKS:
        delta = np.frombuffer(read("stencil-" + k), "i1")
        check(k, direct + delta[project(wide, k)])
    blocks, q, first = combine(words, ptr)
    mixed = hash6(blocks)
    key = mixed >> 43
    fingerprint = (mixed >> 35).astype(np.uint8)
    for name in ("tag", "plain", "direct"):
        table = np.frombuffer(read("block-" + name), "i1")
        base = direct if name == "direct" else fixed
        sums = np.add.reduceat(base, first)
        if name == "plain":
            delta = table[key]
        else:
            tags = table[::2].view("u1")
            delta = np.where(tags[key] == fingerprint, table[1::2][key], 0)
        check("block_" + name, sums + delta, q)
    return len(indices)


def panel(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    pairs = [reference(group, i, hashes[i], files) for i in ids]
    y = np.stack([t for t, _ in pairs])
    pred = {k: np.stack([row[k] for _, row in pairs]) for k in pairs[0][1]}

    def summary(active):
        t = y[:, active]
        return {k: prior.stats(t, p[:, active]) for k, p in pred.items()}

    out = {
        "inputs": files,
        "texts": int(y.shape[1]),
        "families": [PROFILES[i][0] for i in ids],
        "methods": summary(slice(None)),
        "per_family": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(p - t).sum()) / float(t.sum()), 5)
                for k, p in row.items()
            }
            for i, (t, row) in zip(ids, pairs, strict=True)
        },
    }
    if group == old.GROUP:
        info = json.loads((old.SOURCE / "groups.json").read_bytes())
        columns = np.asarray([v[1] for v in info])
        out["fields"] = {k: summary(columns == k) for k in sorted(set(columns))}
    if group in (old.GROUP, "practical", "challenge"):
        texts = [s.encode() for p in paths(group) for s in json.loads(p.read_bytes())]
        out["checked_layouts"] = sum(
            compare_layout(i, texts, row)
            for i, (_, row) in zip(ids, pairs, strict=True)
        )
    print(
        group, {k: round(v["wape"], 3) for k, v in out["methods"].items()}, flush=True
    )
    return out


def report(validation):
    old.check_frozen()
    tables = {i: weights(i) for i in suite.PILOT}
    out = {
        "reference": BASE,
        "extra_data": MIXED.digests,
        "parameters": {PROFILES[i][0]: v for i, v in tables.items()},
        "validation": {g: panel(g, tables) for g in GROUPS},
    }
    if not validation:
        assert out == json.loads(VALIDATE.read_bytes())
        out.update(family_timing.measure(suite, JOBS, tables, reference))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    test = args.stage == "validation"
    export(VALIDATE if test else REPORT, report(test), args.check)
