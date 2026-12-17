"""Validate single- and joint-lookup layouts against the earlier scalar results."""

import argparse
import functools
import json

import family_timing
import field_benchmark as field
import field_report
import lean_benchmark as suite
import numpy as np
import stencil_benchmark as pilot
from block_fit import combine
from boundary_fit import windows
from boundary_labels import OUT
from boundary_report import export
from delta_fit import base_rates
from energy import digest
from language_report import read_predictions
from lean_benchmark import DIR, GROUPS, JOBS, NATIVE, OPS, paths, profiles, weights
from profiles import BASE, PROFILES, ROOT
from query_report import stats
from six_fit import hash6
from technical_fit import MIXED

REPORT = ROOT / "docs/lean.json"
VALIDATION = DIR / "validation.json"


@functools.cache
def previous():
    return field.check_frozen()["parameters"]


def reference(group, i, sha, files):
    family = PROFILES[i][0]
    y, control = field_report.reference(group, i, previous()[family], files)
    data = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y)).astype(
        np.int64
    )
    p = dict(zip(OPS, data, strict=True))
    for name in p.keys() & control.keys():
        np.testing.assert_array_equal(p[name], control[name])
    if group != field.GROUP:
        old = read_predictions(
            pilot.DIR / f"{group}-{i}.bin", pilot.OPS, pilot.weights(i), files, len(y)
        )
        for key in ("block_tag", "block_direct"):
            np.testing.assert_array_equal(p[key], old[pilot.OPS.index(key)])
    for key in ("select", "mask", "reverse", "word", "word_mask"):
        np.testing.assert_array_equal(p[key], p["block_tag"])
    np.testing.assert_array_equal(p["block_direct"], p["mask3"])
    for key in ("three", "five"):
        np.testing.assert_array_equal(p["select_" + key], p["joint_" + key])
    lengths, _ = field_report.layout(group)
    assert (data <= lengths).all()
    return y, {**p, "stride": control["stride"]}


def layout(i, texts, p):
    # Ordinary, unsampled inputs only. Keep multibyte scalars and partial
    # pairs but omit all inputs handled by the dedicated run tables.
    idx = [
        j
        for j, t in enumerate(texts)
        if len(t.encode()) <= 2048
        and t
        and len(set(t)) > 1
        and not (t.isascii() and t.isdigit())
    ]
    batch = [texts[j].encode() for j in idx]
    words, n, ptr = windows(batch, 2)
    other, lengths, q = windows(batch, 3)
    np.testing.assert_array_equal(n, lengths)
    blocks, rows, first = combine(words, ptr)
    h = hash6(blocks)
    key = h >> 43
    tag = (h >> 35).astype("u1")

    def read(k):
        return (OUT / f"{k}-{PROFILES[i][0]}.bin").read_bytes()

    def check(name, values, starts, bias=0):
        sums = np.add.reduceat(values.astype(np.int64), starts[:-1])
        np.testing.assert_array_equal(
            np.clip((sums + bias + 32) >> 6, 1, n), p[name][idx]
        )

    def direct(data):
        return (
            np.frombuffer(data, "u1", count=1 << 24)[words & 0xFFFFFF].astype(np.int32)
            - 64
        )

    check("tech_direct", direct(read("technical-direct")), ptr)
    stride = np.frombuffer(read("technical-stride"), "u1")
    check("tech_stride", stride[other >> 8].astype(np.int32) - 64, q, 40)
    for name in ("three", "five"):
        raw = read("joint-" + name)
        start = (16 if name == "three" else 17) << 20
        base = (
            direct(raw)
            if name == "three"
            else (base_rates(raw[:start], words) * 64).astype(np.int32)
        )
        slots = np.frombuffer(raw, "i1", offset=start).reshape(-1, 2)
        delta = np.where(tag == slots[key, 0].view("u1"), slots[key, 1], 0)
        check("joint_" + name, np.add.reduceat(base, first) + delta, rows)
    return len(idx)


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    result = [reference(group, i, tables[i], files) for i in ids]
    y = np.stack([t for t, _ in result])
    pred = {k: np.stack([row[k] for _, row in result]) for k in result[0][1]}
    sub = {}
    if group in (field.GROUP, "syntax"):
        raw = field.SOURCE if group == field.GROUP else field.old.SOURCE
        labels = np.asarray(
            [r[1] for r in json.loads((raw / "groups.json").read_bytes())]
        )
        for k in sorted(set(labels)):
            sel = labels == k
            sub[str(k)] = {
                name: stats(y[:, sel], v[:, sel])["wape"] for name, v in pred.items()
            }
    methods = {k: stats(y, v) for k, v in pred.items()}
    out = {
        "files": files,
        "texts": y.shape[1],
        "families": [PROFILES[i][0] for i in ids],
        "pairs": y.size,
        "methods": methods,
        "subsets": sub,
    }
    if group in (field.GROUP, "syntax", "practical", "challenge"):
        texts = [s for file in paths(group) for s in json.loads(file.read_bytes())]
        out["checked"] = sum(
            layout(i, texts, row) for i, (_, row) in zip(ids, result, strict=True)
        )
    print(group, {k: v["wape"] for k, v in methods.items()}, flush=True)
    return out


def report(validation):
    exe = digest(NATIVE / "target/release/v2-benchmark")
    assert exe == (DIR / "executable.sha256").read_text().strip()
    tables = {i: weights(i) for i in pilot.PILOT}
    out = {
        "reference": BASE,
        "executable": exe,
        "training": MIXED.digests,
        "tables": {PROFILES[i][0]: v for i, v in tables.items()},
        "validation": {g: panel(g, tables) for g in GROUPS},
    }
    if not validation:
        assert out == json.loads(VALIDATION.read_bytes())
        out.update(family_timing.measure(suite, JOBS, tables, reference))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    verify = args.stage == "validation"
    export(VALIDATION if verify else REPORT, report(verify), args.check)
