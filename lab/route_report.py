"""Measure counts-only calibration and a 512-probe approximation to an unseen route."""

import argparse
import json
from statistics import fmean

import audit_runner
import numpy as np
import panel_report
from audit_runner import EXACT, PROXIES, predict, scores
from boundary_report import export
from energy import digest
from language_benchmark import check_inputs
from language_report import independent_counts
from profiles import BASE, PROFILES, ROOT
from route_fit import MANIFEST, PROBES
from transfer_references import DIR, PINNED, SOURCE

REPORT = ROOT / "docs/routes.json"
LOOKUP = {row[0]: i for i, row in enumerate(PROFILES)}


def controls():
    checks, independent, rows, texts, _ = panel_report.data()
    assert all(r["differences"] == 0 for r in checks["checks"].values())
    assert all(
        row[i] == raw[i]
        for row, raw in zip(independent, rows, strict=True)
        for i in EXACT
    )
    return texts, rows, checks["files"]


def transfer():
    check_inputs(SOURCE, PINNED)
    raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    assert raw.shape == (24642, len(PROFILES))
    truth, _ = independent_counts(raw, SOURCE, DIR)
    np.testing.assert_array_equal(raw, truth)
    return json.loads((DIR / "inputs.json").read_bytes()), truth.tolist(), PINNED


def summary(rows, ids):
    selected = [rows[PROFILES[i][0]] for i in ids]
    methods = {}
    for k in selected[0]:
        values = [r[k] for r in selected]
        methods[k] = {
            "mean_wape": round(fmean(values), 4),
            "max_wape": max(values),
            "families_under_five": sum(v <= 5 for v in values),
        }
    return methods


def one(i, family, texts, targets, plan):
    reference = [r[i] for r in targets]
    nearest = LOOKUP[plan["nearest"]]
    assert i != nearest and family not in plan["q16"]
    assert all(LOOKUP[k] in EXACT for k in plan["q16"])
    preds, tables = {}, {}
    for key, args in (
        ("total", {"prefix": "proxy"}),
        ("blend", {"prefix": "blend"}),
        ("neighbor", {"donor": nearest}),
        ("preview", {}),
    ):
        if key == "preview" and i not in EXACT:
            continue
        p, tables[key] = predict(i, texts, **args)
        for name in ("bytes4", "chars4", "v2fast", "v2balanced"):
            if key == "total":
                preds[name] = p[name]
            else:
                assert preds[name] == p[name]
        for op in ("fast", "balanced"):
            preds[f"{key}_{op}"] = p[op]
    if family == "mistral-legacy":
        # This family has no aligned training spans, even in the preview.
        assert tables["preview"] == tables["total"]
    return {k: scores(a, reference)["wape"] for k, a in preds.items()}, tables


def report():
    plan = json.loads(MANIFEST.read_bytes())
    assert plan["probes"] == PROBES
    routes = (SOURCE / "methods.tsv").read_text().splitlines()
    out = {"reference": BASE, "calibration": plan, "routes": {}, "tables": {}}
    for name, func in (("transfer", transfer), ("panel", controls)):
        texts, targets, sha = func()
        data = {}
        for i, (family, model, quality) in enumerate(PROFILES):
            who, grade, method = routes[i].split("\t")
            assert (who, grade) == (model, quality)
            out["routes"][family] = {"quality": quality, "method": method}
            row, tables = one(i, family, texts, targets, plan["families"][family])
            assert out["tables"].setdefault(family, tables) == tables
            data[family] = row
            print(name, family, row, flush=True)
        out[name] = {
            "documents": len(texts),
            "inputs": sha,
            "verifiable": summary(data, EXACT),
            "proxy_agreement": summary(data, PROXIES),
            "families": data,
        }
    out["executable"] = digest(audit_runner.binary())
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    export(REPORT, report(), args.check)
