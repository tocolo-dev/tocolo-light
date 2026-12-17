"""Audit the cross-family benchmarks and retain only aggregate measurements."""

import argparse
import hashlib
import json
import math
import platform
import subprocess
from collections import defaultdict
from statistics import fmean, median

from boundary_count import EXACT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import errors, timing
from panel_benchmark import (
    ALL,
    DEV,
    LONG,
    OPS,
    TIMED,
    hashes,
    path,
    paths,
    tag,
)
from panel_references import NAMES, PANEL, labels, model
from profiles import PROFILES, ROOT
from v2_benchmark import LAB, TOKENX_SHA

REPORT = ROOT / "docs/panel.json"
PROXY = tuple(i for i in ALL if i not in EXACT)
METHODS = TIMED + ("tokenx",)


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def data():
    checks = json.loads((PANEL / "verified.json").read_bytes())
    counts = PANEL / "references.tsv"
    assert digest(counts) == checks["digest"]
    rows = [list(map(int, r.split())) for r in counts.read_text().splitlines()]
    original = labels()
    assert len(rows) == len(original) == checks["documents"]
    for i in EXACT:
        r = checks["checks"][PROFILES[i][0]]
        diff = [abs(a[i] - b[i]) for a, b in zip(rows, original, strict=True)]
        assert r["model"] == model(i) and r["tokens"] == sum(t[i] for t in rows)
        assert sum(d > 0 for d in diff) == r["differences"]
        assert sum(diff) == r["absolute_gap"] and max(diff) == r["max_gap"]
    docs = []
    groups = defaultdict(list)
    for name, file in zip(NAMES, paths("panel"), strict=True):
        folder = LAB / name
        for key, value in checks["files"][name].items():
            assert digest(folder / key) == value
        assert digest(folder / "methods.tsv") == checks["routes_digest"]
        meta = json.loads((folder / "groups.json").read_bytes())
        texts = json.loads(file.read_bytes())
        with (folder / "texts.jsonl").open() as stream:
            assert texts == list(map(json.loads, stream))
        for (source, kind, language), s in zip(meta, texts, strict=True):
            assert name == source and len(s) > 0
            j = len(docs)
            groups[name].append(j)
            groups[kind].append(j)
            if name == "tydi5":
                groups[f"tydi_{language}"].append(j)
            docs.append(s)
    assert len(docs) == len(rows) == len(set(docs))
    return checks, rows, original, docs, groups


def read(group, i, tables):
    methods = ("tokenx",) if i is None else TIMED
    files = {p.name: digest(p) for p in paths(group)}
    jobs = []
    for index in range(PROCESSES):
        run = json.loads(path(group, i, index).read_bytes())
        validate(run, group, tag(0 if i is None else i), index, files, tables, methods)
        if jobs:
            assert jobs[0]["counts"] == run["counts"]
        jobs.append(run)
    return jobs


def risk(truth, predicted):
    larger = [(a, b) for a, b in zip(truth, predicted, strict=True) if a >= 20]
    small = [abs(a - b) for a, b in zip(truth, predicted, strict=True) if a < 20]
    tail = sorted(abs(a - b) / a for a, b in larger)
    k = len(tail)
    return {
        "p99_pct_20_plus": round(100 * tail[math.ceil(0.99 * k) - 1], 3),
        "under_by_over_10_pct_20_plus": round(
            100 * sum(10 * b < 9 * a for a, b in larger) / k, 3
        ),
        "mae_under_20": round(fmean(small), 4) if small else None,
    }


def wape(truth, pred):
    return round(
        100 * sum(abs(a - b) for a, b in zip(truth, pred, strict=True)) / sum(truth), 4
    )


def summarize(jobs, t, include_processes=False):
    rows = {}
    for op, values in jobs[0]["counts"].items():
        assert len(t) == len(values)
        row = timing(jobs, op, len(t), sum(t))
        if not include_processes:
            row = {k: row[k] for k in ("ns", "uJ", "cores")}
        row.update(errors(t, values))
        row.update(risk(t, values))
        rows[op] = row
    return rows


def older(weights):
    raw = [
        list(map(int, line.split()))
        for n in DEV
        for line in (LAB / n / "labels.tsv").read_text().splitlines()
    ]
    by_family = {}
    for i in EXACT:
        run = json.loads((PANEL / f"dev-{i}.json").read_bytes())
        assert weights[i] == run["tables"] and tuple(run["counts"]) == OPS
        t = [r[i] for r in raw]
        by_family[PROFILES[i][0]] = {k: wape(t, v) for k, v in run["counts"].items()}
    return {
        "documents": len(raw),
        "family_wape": by_family,
        "mean_wape": {
            k: round(fmean(row[k] for row in by_family.values()), 4) for k in OPS
        },
    }


def combine(by_family, indices):
    families = [by_family[PROFILES[i][0]]["methods"] for i in indices]
    out = {}
    for op in METHODS:
        records = [family[op] for family in families]
        summary = {
            k: round(fmean(r[k] for r in records), 4)
            for k in (
                "wape",
                "bias_pct",
                "within_5_pct_20_plus",
                "p90_pct_20_plus",
                "p99_pct_20_plus",
                "mae_under_20",
                "under_by_over_10_pct_20_plus",
            )
        }
        for k in ("ns", "uJ", "cores"):
            summary[k] = round(median(r[k] for r in records), 6)
        summary["worst_family_wape"] = max(r["wape"] for r in records)
        for comp in ("regular", "sampled"):
            speedups = [family[comp]["ns"] / family[op]["ns"] for family in families]
            savings = [family[comp]["uJ"] / family[op]["uJ"] for family in families]
            summary[comp + "_speedup"] = round(median(speedups), 2)
            summary[comp + "_min_speedup"] = round(min(speedups), 2)
            summary[comp + "_energy_ratio"] = round(median(savings), 2)
            summary[comp + "_goals_met"] = sum(
                v >= 10 and r["wape"] <= 5
                for v, r in zip(speedups, records, strict=True)
            )
        out[op] = summary
    return out


def panel(rows, original, docs, groups, weights):
    node = read("panel", None, {})
    tokenx = node[0]["counts"]["tokenx"]
    lengths = [len(s.encode()) for s in docs]
    by_family = {}
    parts = defaultdict(list)
    for i in ALL:
        family = PROFILES[i][0]
        jobs = read("panel", i, weights[i])
        counts = jobs[0]["counts"]
        truth = [r[i] for r in rows]
        assert counts["regular"] == [r[i] for r in original]
        assert counts["bytes4"] == [(n + 3) // 4 for n in lengths]
        assert counts["chars4"] == [(len(s) + 3) // 4 for s in docs]
        for op in OPS:
            assert all(1 <= k <= n for k, n in zip(counts[op], lengths, strict=True))
        methods = summarize(jobs, truth, i == 0)
        methods.update(summarize(node, truth, i == 0))
        by_family[family] = {
            "model": model(i),
            "tokens": sum(truth),
            "at_least_20": sum(t >= 20 for t in truth),
            "methods": methods,
        }
        if i not in EXACT:
            continue
        for name, idx in groups.items():
            t = [truth[j] for j in idx]
            parts[name].append(
                {
                    op: wape(t, [v[j] for j in idx])
                    for op, v in {**counts, "tokenx": tokenx}.items()
                }
            )
    return {
        "bytes": sum(lengths),
        "max_bytes": max(lengths),
        "families": {PROFILES[i][0]: by_family[PROFILES[i][0]] for i in EXACT},
        "exact_summary": combine(by_family, EXACT),
        "estimated_references": {
            PROFILES[i][0]: by_family[PROFILES[i][0]] for i in PROXY
        },
        "agreement_summary": combine(by_family, PROXY),
        "groups": {
            k: {
                "inputs": len(groups[k]),
                "mean_wape": {
                    op: round(fmean(r[op] for r in part), 4) for op in METHODS
                },
                "o200k_wape": part[0],
            }
            for k, part in parts.items()
        },
    }


def long(weights):
    docs = [s for p in paths("128000") for s in json.loads(p.read_bytes())]
    result = {
        "documents": len(docs),
        "bytes": sum(len(s.encode()) for s in docs),
        "families": {},
    }
    for i in LONG:
        jobs = read("128000", i, weights[i])
        truth = jobs[0]["counts"]["regular"]
        if i == 0:
            assert truth == [
                t
                for p in paths("128000")
                for t in json.loads(p.with_suffix(".counts").read_bytes())
            ]
        result["families"][PROFILES[i][0]] = {
            "tokens": sum(truth),
            "methods": summarize(jobs, truth, True),
        }
    return result


def report():
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    checks, rows, original, docs, groups = data()
    weights = {i: hashes(i) for i in ALL}
    return {
        "reference": BASE,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "tokenx": TOKENX_SHA,
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "references": checks,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(w) for i, w in weights.items()
        },
        "development": older(weights),
        "panel": panel(rows, original, docs, groups, weights),
        "long": long(weights),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    export(REPORT, report(), cli.parse_args().check)
