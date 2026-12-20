"""Audit the portable agent summaries with standard-library Python only."""

import argparse
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PROFILES = (0, 5, 8, 10, 11)
CAPS = (16384, 32768, 65536, 131072)
RESERVES = (0, 1, 2, 5, 10)
ROLLING = {
    "rolling",
    "auto",
    "scan",
    "both",
    "both_scan",
    "correct",
    "legacy",
    "stream",
}


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def metadata(name):
    return json.loads((HERE / name).read_bytes())


def rows(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def index(data, *keys):
    result = {tuple(r[k] for k in keys): r for r in data}
    assert len(result) == len(data)
    return result


def pooled(data):
    keep = [r for r in data if int(r["profile"]) != 10]
    assert {int(r["profile"]) for r in keep} == {0, 5, 8, 11}
    total = sum(int(r["tokens"]) for r in keep)
    return sum(float(r["wape_pct"]) * int(r["tokens"]) for r in keep) / total


def warnings(root, source, data):
    idx = index(rows(root, "warnings"), "rule", "profile")
    rules = ("never", "spread16384_170", "bytes_16384")
    assert len(idx) == len(rules) * (len(PROFILES) + 1)
    assert source["timed"] == source["all"]
    for rule in rules:
        pooled_row = idx[rule, "pooled"]
        for i in (*map(str, PROFILES), "pooled"):
            r = idx[rule, i]
            assert int(r["scenarios"]) == 1024 * (4 if i == "pooled" else 1)
            assert int(r["turns"]) == 1024
            assert int(r["bytes"]) == source["all"]["added_bytes"]["total"]
            assert 0 <= int(r["issues_flagged"]) <= int(r["flagged"]) <= 1024
            assert (
                16384 * int(r["flagged"]) <= int(r["flagged_bytes"]) <= int(r["bytes"])
            )
            assert int(r["request_bytes_flagged"]) >= int(r["flagged_bytes"])
            assert 0 <= int(r["severe_issues"]) <= min(128, int(r["severe"]))
            assert int(r["severe"]) <= int(r["large"]) <= int(r["scenarios"])
            for field in ("large", "severe"):
                assert int(r[field + "_caught"]) <= int(r[field])
                assert r[field] == idx["never", i][field]
            assert int(r["severe_caught"]) <= int(r["large_caught"])
            for field in (
                "flagged",
                "issues_flagged",
                "flagged_bytes",
                "request_bytes_flagged",
            ):
                assert r[field] == pooled_row[field]
            if rule == "never":
                assert int(r["flagged"]) == int(r["large_caught"]) == 0
                if i != "pooled":
                    assert int(r["max_overlooked"]) == int(
                        data[i, "rolling", "delta"]["largest_under"]
                    )
            for field in ("flagged", "flagged_bytes", "large_caught", "severe_caught"):
                assert int(r[field]) <= int(idx["bytes_16384", i][field])
        for field in ("scenarios", "large", "large_caught", "severe", "severe_caught"):
            assert int(pooled_row[field]) == sum(
                int(idx[rule, str(i)][field]) for i in PROFILES if i != 10
            )


def checks(root):
    panel = root.name
    manifest, file, count, whole = {
        "results": ("issues.json", "truth.json", 18, 9),
        "confirmation": ("confirm.json", "confirm_truth.json", 24, 9),
        "residual": ("reserve.json", "reserve_truth.json", 17, 4),
        "repetition": ("warning.json", "warning_truth.json", 17, 4),
    }[panel]
    source = metadata(manifest)
    pins = metadata(file)
    assert source["steps"] == 8 and source["minimum_seed_bytes"] == 65536
    assert source["all"]["issues"] == 128
    assert source["timed"]["issues"] == (128 if panel == "repetition" else 32)
    assert source["all"]["prefix_bytes"]["min"] >= 65536
    if panel == "confirmation":
        assert source["exclude"] == sha("issues.json")
    if panel == "repetition":
        assert source["prior"] == sha("reserve.json") and source["skip"] == 256
    if panel == "residual":
        assert source["prior"] == sha("confirm.json")
        packs = metadata("residual_packs.json")
        assert packs["selection"] == sha("RESIDUAL.md")
        assert packs["source"] == sha("sparse.rs")
        assert len(packs["packs"]) == 19
        assert all(len(v) == 6 for v in packs["packs"].values())
    control = index(rows(root, "controls"), "profile")
    assert len(control) == 5
    for i in PROFILES:
        r, pin = control[str(i),], pins[str(i)]
        assert (
            r["model"] == metadata("truth.json")[str(i)]["model"]
            and int(r["requests"]) == 1152
        )
        assert r["truth_hash"] == pin["reference"] and pin["corpus"] == sha(manifest)
        assert all(int(v) == 0 for k, v in r.items() if k.endswith("_differ"))
        if panel != "results":
            assert pin["encoders"] == sha("truth.json")
    assert pins["10"]["reference"] == pins["11"]["reference"]
    assert len({p["reference"] for p in pins.values()}) == 4

    raw = rows(root, "accuracy")
    metrics = ("delta", "total", "end", "net")
    methods = {r["method"] for r in raw}
    assert len(methods) == count
    data = index(raw, "profile", "method", "metric")
    assert len(raw) == len(metrics) * len(PROFILES) * len(methods)
    for i, k, op in product(map(str, PROFILES), methods, metrics):
        r = data[i, k, op]
        n = int(r["observations"])
        assert n == (1024 if op in ("delta", "total") else 128)
        assert int(r["tokens"]) == int(data[i, "regular", op]["tokens"]) > 0
        assert 0 <= int(r["under10"]) <= int(r["under5"]) <= int(r["different"]) <= n
        if k in {"regular", "stream", "hf", "exact_add", "hf_add"}:
            assert float(r["wape_pct"]) == int(r["different"]) == 0
        assert abs(float(r["bias_pct"])) <= float(r["wape_pct"]) + 1e-5
        if k == "auto" and op in ("delta", "net"):
            assert r["wape_pct"] == data[i, "rolling", op]["wape_pct"]
        if k == "warn":
            assert r == dict(data[i, "rolling", op], method="warn")

    groups = {}
    for r in rows(root, "sizes"):
        groups.setdefault((r["profile"], r["method"], r["metric"]), []).append(r)
    for i, k, op in product(map(str, PROFILES), methods, ("delta", "end")):
        bins = groups[i, k, op]
        assert len(bins) == (4 if op == "delta" else 3)
        ref = data[i, k, op]
        for f in ("observations", "tokens", "under10", "under5", "different"):
            assert sum(int(r[f]) for r in bins) == int(ref[f])
        val = sum(int(r["tokens"]) * float(r["wape_pct"]) for r in bins) / int(
            ref["tokens"]
        )
        assert abs(val - float(ref["wape_pct"])) < 1.1e-6

    if panel == "repetition":
        warnings(root, source, data)
    small = rows(root, "fragments") if panel != "repetition" else []
    idx = index(small, "profile", "method", "writes_per_turn")
    keys = {r["method"] for r in small}
    writes = ("64",) if panel == "residual" else ("1", "8", "64")
    assert len(idx) == len(writes) * 5 * len(keys)
    for i, k, w in product(map(str, PROFILES), keys, writes):
        r = idx[i, k, w]
        if panel == "residual":
            assert int(r["boundaries"]) == 1152 and int(r["different"]) == 0
            continue
        ref = data[i, k, "delta"]
        if k in ROLLING or w == "1":
            assert int(r["changed_totals"]) == int(r["max_change"]) == 0
            assert r["wape_pct"] == ref["wape_pct"]
        if k == "exact_add":
            assert r["wape_pct"] == idx[i, "hf_add", w]["wape_pct"]

    limits = rows(root, "budgets")
    budget = index(limits, "operation", "profile", "method", "budget", "reserve_pct")
    for op in ("whole", "append"):
        keys = {r["method"] for r in limits if r["operation"] == op}
        assert len(keys) == (whole if op == "whole" else len(methods))
        for i, k, b in product(map(str, PROFILES), keys, map(str, CAPS)):
            prev = None
            for p in map(str, RESERVES):
                r = budget[op, i, k, b, p]
                full = budget[op, i, "regular", b, "0"]
                for f in ("decisions", "overflows"):
                    assert r[f] == full[f]
                n, over, checked, fit, miss = (
                    int(r[f])
                    for f in (
                        "decisions",
                        "overflows",
                        "verified",
                        "verified_fits",
                        "missed",
                    )
                )
                assert 0 <= checked <= n and 0 <= miss <= over <= n
                assert checked == fit + over - miss
                assert (int(r["largest_missed_tokens"]) > 0) == (miss > 0)
                if k in {"regular", "stream", "hf"}:
                    assert miss == 0
                if prev:
                    assert checked >= prev[0] and miss <= prev[1]
                prev = checked, miss
    for k in ["rolling", "correct", "quick2", "three", "pair", "bytes4"]:
        if k not in methods:
            continue
        delta = pooled([r for r in raw if r["method"] == k and r["metric"] == "delta"])
        print(root.name, k, "growth WAPE", round(delta, 3))
    return methods


def parity():
    info = metadata("confirm.json")["timed"]
    root = RESULTS / "integrated"
    inputs = index(rows(root, "inputs"), "profile", "writes")
    assert len(inputs) == 10
    for i, w in product(map(str, PROFILES), ("1", "64")):
        r = inputs[i, w]
        assert int(r["pushes"]) == int(w) * 256
        assert int(r["bytes"]) == info["added_bytes"]["total"]
    values = rows(root, "parity")
    assert len(index(values, "panel", "profile", "method", "writes")) == 120
    assert len({r["binary"] for r in values}) == 1
    assert all(
        int(r["different"]) == 0 and int(r["boundaries"]) == 1152 for r in values
    )
    print("linked comparisons", sum(int(r["boundaries"]) for r in values))


def intervals(panels):
    table = rows(RESULTS, "intervals")
    idx = index(table, "panel", "profile", "method", "metric")
    assert len(idx) == 6 * 8 * 4 + (6 + 3 + 4) * 3
    all_data = {
        p.name: index(rows(p, "accuracy"), "profile", "method", "metric")
        for p in panels
    }
    for (name, profile, method, metric), r in idx.items():
        groups = list(all_data) if name == "four_sets" else [name]
        profiles = ["0", "5", "8", "11"] if profile == "pooled" else [profile]
        sub = [all_data[g][i, method, metric] for g in groups for i in profiles]
        assert int(r["issues"]) == len(groups) * 128 and int(r["draws"]) == 10000
        for f in ("observations", "tokens", "under10"):
            assert int(r[f]) == sum(int(row[f]) for row in sub)
        for f in ("largest_under", "largest_over"):
            assert int(r[f]) == max(int(row[f]) for row in sub)
        pct = 100 * int(r["abs_error"]) / int(r["tokens"])
        assert abs(float(r["wape_pct"]) - pct) < 1e-6
        assert (
            abs(
                pct
                - sum(float(x["wape_pct"]) * int(x["tokens"]) for x in sub)
                / int(r["tokens"])
            )
            < 1e-6
        )
        assert int(r["issues_severe"]) <= min(int(r["issues"]), int(r["severe"]))
        assert 0 <= int(r["severe"]) <= int(r["miss512"]) <= int(r["observations"])
        ref = idx[name, profile, r["reference"], metric]
        assert abs(float(r["change_pp"]) - (pct - float(ref["wape_pct"]))) < 1.1e-6
        for key in ("wape", "change"):
            assert float(r[key + "_lo"]) <= float(r[key + "_hi"])
        if r["reference"] == method:
            assert float(r["change_lo"]) == float(r["change_hi"]) == 0
    print("clustered estimates", len(idx))


def timing(root):
    loads = rows(root, "guard")
    sparse = root.name in ("residual", "repetition")
    assert len(loads) == (1 if sparse else 2)
    for r in loads:
        assert int(r["accepted"]) == 55 and int(r["discarded"]) >= 0
        assert int(r["builders_peak"]) == int(r["other_tests_peak"]) == 0
        assert float(r["pre_peak"]) <= 0.15 and float(r["background_peak"]) <= 0.18
        assert float(r["max_gap_s"]) <= 0.60
    data = rows(root, "times")
    if sparse:
        for r in data:
            r["operation"] = "update"
    linked = root.name == "integrated"
    op = "writes" if linked else "operation"
    idx = index(data, "profile", "method", op)
    assert (
        len(data)
        == {
            "results": 225,
            "confirmation": 165,
            "integrated": 90,
            "residual": 55,
            "repetition": 55,
        }[root.name]
    )
    for r in data:
        i, k, mode = r["profile"], r["method"], r[op]
        assert int(i) in PROFILES and int(r["rotations"]) == 11
        assert all(
            math.isfinite(float(r[f])) and float(r[f]) >= 0
            for f in ("ns", "cpu_ns", "energy_nj", "instructions", "cycles", "setup_ns")
        )
        target = "regular" if mode == "whole" else "stream"
        base = idx[i, target, mode]
        ratio = float(base["ns"]) / float(r["ns"])
        assert math.isclose(ratio, float(r["speed"]), rel_tol=2e-4, abs_tol=1e-4)
        assert (
            float(r["min_speed"]) <= float(r["paired_speed"]) <= float(r["max_speed"])
        )
        if linked or mode == "advance":
            total = float(r["from_scratch_episode_ns"])
            assert total > 0
            assert (
                abs(
                    float(base["from_scratch_episode_ns"]) / total
                    - float(r["from_scratch_speed"])
                )
                < 0.0002
            )
        if sparse:
            rel = float(idx[i, "rolling", mode]["ns"]) / float(r["ns"])
            assert math.isclose(rel, float(r["vs_rolling"]), rel_tol=2e-4, abs_tol=1e-4)
        elif linked:
            assert int(r["pushes"]) == int(mode) * 256
        else:
            assert float(r["min_ns"]) <= float(r["ns"]) <= float(r["max_ns"])
            if mode == "seed":
                assert (i, k, "advance") in idx
    print(root.name, "guarded rotations", sum(int(r["accepted"]) for r in loads))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accuracy-only", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    panels = (
        RESULTS,
        RESULTS / "confirmation",
        RESULTS / "residual",
        RESULTS / "repetition",
    )
    for folder in panels:
        checks(folder)
    parity()
    intervals(panels)
    if not args.accuracy_only:
        for folder in (*panels, RESULTS / "integrated"):
            timing(folder)
    print("portable checks passed")
