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
    prospect = root.parent.name == "prospect"
    manifest, file, count, whole = {
        "results": ("issues.json", "truth.json", 18, 9),
        "confirmation": ("confirm.json", "confirm_truth.json", 24, 9),
        "residual": ("reserve.json", "reserve_truth.json", 17, 4),
        "repetition": ("warning.json", "warning_truth.json", 17, 4),
        "adapt32": ("adapt_inputs.json", "adapt_truth32.json", 26, 11),
        "adapt8": ("adapt_inputs.json", "adapt_truth8.json", 26, 11),
        "records": ("language_cases.json", "language_records.json", 28, 15),
        "plain": ("language_cases.json", "language_plain.json", 28, 15),
    }[panel]
    if prospect:
        assert panel in ("records", "plain")
        manifest, file = "prospect_cases.json", f"prospect_{panel}.json"
        count, whole = 32, 17
    source = metadata(manifest)
    pins = metadata(file)
    mixed = panel in ("records", "plain")
    adjusted = panel.startswith("adapt") or mixed
    steps = 16 if mixed and not prospect else 32 if panel == "adapt32" else 8
    if mixed:
        assert source["agents"]["steps"] == steps
        source = source["agents"][panel]
        if prospect:
            assert source["timed"]["issues"] == 32
        else:
            assert source["shared_additions"] == 0
    else:
        assert source["minimum_seed_bytes"] == 65536
        if adjusted:
            source = source["panels"][str(steps)]
        assert source["steps"] == steps
        assert source["timed"]["issues"] == (128 if panel == "repetition" else 32)
    assert source["all"]["issues"] == 128
    if panel == "records" and prospect:
        assert source["all"]["prefix_bytes"]["min"] >= 32768
        assert source["timed"]["prefix_bytes"]["min"] >= 65536
    elif panel != "plain":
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
        assert r["model"] == metadata("truth.json")[str(i)]["model"] and int(
            r["requests"]
        ) == 128 * (1 + steps)
        if mixed:
            assert pin["selection"] == sha("PROSPECT.md" if prospect else "LANGUAGE.md")
            assert pin["steps"] == steps and pin["profile"] == i
        elif adjusted:
            assert pin["selection"] == sha("ADAPT.md") and pin["steps"] == steps
            assert pin["packs"] == sha("adapt_packs.json") and pin["profile"] == i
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
        assert n == (128 * steps if op in ("delta", "total") else 128)
        assert int(r["tokens"]) == int(data[i, "regular", op]["tokens"]) > 0
        assert 0 <= int(r["under10"]) <= int(r["under5"]) <= int(r["different"]) <= n
        if k in {"regular", "stream", "hf"} or (
            not adjusted and k in {"exact_add", "hf_add"}
        ):
            assert float(r["wape_pct"]) == int(r["different"]) == 0
        if k == "hf_add" and "exact_add" in methods:
            assert r["wape_pct"] == data[i, "exact_add", op]["wape_pct"]
        if k in ("fit_auto", "mixed_auto", "dual_auto") and op in ("delta", "net"):
            assert r["wape_pct"] == data[i, k.replace("auto", "roll"), op]["wape_pct"]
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
        limit = 4 if op == "delta" else 3
        assert len(bins) == limit or (mixed and 0 < len(bins) < limit)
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
    writes = ("64",) if adjusted or panel == "residual" else ("1", "8", "64")
    if prospect:
        assert keys == {"dual_roll", "dual_auto", "dual_scan"}
    elif mixed:
        assert keys == {"mixed_roll", "mixed_auto", "mixed_scan"}
    elif adjusted:
        assert keys == {"fit_roll", "fit_auto", "fit_scan"}
    assert len(idx) == len(writes) * 5 * len(keys)
    for i, k, w in product(map(str, PROFILES), keys, writes):
        r = idx[i, k, w]
        if adjusted or panel == "residual":
            assert (
                int(r["boundaries"]) == 128 * (steps + 1) and int(r["different"]) == 0
            )
            if adjusted:
                assert int(r["writes"]) == 128 * steps * 64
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
    if adjusted:
        drift = index(rows(root, "drift"), "profile", "method", "metric", "turn")
        assert len(drift) == len(PROFILES) * count * 3 * (steps // 8)
        for i, k, op in product(map(str, PROFILES), methods, ("delta", "net", "end")):
            r = drift[i, k, op, str(steps)]
            assert all(r[x] == v for x, v in data[i, k, op].items())
        if steps == 32 or prospect:
            earlier = rows(root, "timed_errors")
            assert len(index(earlier, "profile", "method", "metric")) == len(data)
            for r in earlier:
                assert int(r["observations"]) == (
                    32 if r["metric"] in ("end", "net") else 32 * steps
                )
        if prospect:
            split = index(
                rows(root, "strata"), "profile", "method", "metric", "original_prefix"
            )
            assert len(split) == 2 * len(data)
            for (i, k, op), total in data.items():
                pieces = [split[i, k, op, label] for label in ("64k", "32k")]
                n = steps if op in ("delta", "total") else 1
                assert [int(r["observations"]) for r in pieces] == [59 * n, 69 * n]
                for key in ("tokens", "under10", "under5", "different"):
                    assert sum(int(r[key]) for r in pieces) == int(total[key])
                val = sum(
                    int(r["tokens"]) * float(r["wape_pct"]) for r in pieces
                ) / int(total["tokens"])
                assert abs(val - float(total["wape_pct"])) < 1.1e-6
    for k in [
        "rolling",
        "correct",
        "quick2",
        "three",
        "pair",
        "bytes4",
        "fit_roll",
        "mixed_roll",
        "dual_roll",
        "cap2",
    ]:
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


def intervals(panels, root=RESULTS):
    table = rows(root, "intervals")
    idx = index(table, "panel", "profile", "method", "metric")
    n = (
        32
        if root.parent.name == "prospect"
        else 28
        if root.name in ("records", "plain")
        else 26
    )
    assert len(idx) == (6 * 8 * 4 + (6 + 3 + 4) * 3 if root == RESULTS else 6 * n * 4)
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
            "adapt32": 110,
            "records": 110,
        }[root.name]
    )
    for r in data:
        i, k, mode = r["profile"], r["method"], r[op]
        assert int(i) in PROFILES and int(r["rotations"]) == 11
        if root.name in ("adapt32", "records"):
            steps = 32 if root.name == "adapt32" else 8
            assert int(r["items"]) == (32 if mode == "whole" else 32 * steps)
            selected = "fit_" if root.name == "adapt32" else "dual_"
            a, b = (
                ("pair", selected + "pair")
                if mode == "whole"
                else ("rolling", selected + "roll")
            )
            for field, base_key in [("vs_original", a), ("vs_selected", b)]:
                rel = float(idx[i, base_key, mode]["ns"]) / float(r["ns"])
                assert math.isclose(rel, float(r[field]), rel_tol=2e-4, abs_tol=1e-4)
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


def fits():
    source = metadata("adapt_inputs.json")
    assert source["reserved_issues"] == 768 and source["minimum_seed_bytes"] == 65536
    assert all(h == sha(name) for name, h in source["prior"].items())
    train = source["calibration"]
    assert (train["issues"], train["turns"], train["bytes"]) == (1166, 14173, 35340178)
    labels = metadata("adapt_labels.json")
    assert labels["corpus"] == sha("adapt_inputs.json") and labels["encoders"] == sha(
        "truth.json"
    )
    assert labels["counts"]["10"] == labels["counts"]["11"]
    fit = metadata("adapt_fit.json")
    assert fit["labels"] == sha("adapt_labels.json") and fit["source"] == sha(
        "adapt_fit.rs"
    )
    assert len(fit["fits"]) == 20
    mix = metadata("adapt_mix.json")
    assert mix["hashes"]["agent"] == sha("adapt_fit.json")
    assert (mix["additional_examples"], mix["additional_bytes"]) == (59373, 30089939)
    assert metadata("adapt_prior.json")["parent"] == sha("adapt_mix.json")
    packs = metadata("adapt_packs.json")
    assert packs["original"] == sha("adapt_fit.json") and packs["policies"] == sha(
        "adapt_prior.json"
    )
    assert packs["hashes"]["standard"] == fit["originals"]
    assert len({h for d in packs["hashes"].values() for h in d.values()}) == 20
    assert packs["keys"]["balanced"] == "floor-all-4"
    for key, n in (("adapt", 19), ("mix", 19), ("prior", 17)):
        small = rows(RESULTS, key + "_summary")
        assert len(index(small, "profile", "method", "metric")) == n * 6 * 3
        raw = rows(RESULTS, key + "_screen")
        assert len(index(raw, "profile", "method", "metric", "panel")) == n * 5 * 16
        for r in small:
            profiles = (
                {"0", "5", "8", "11"} if r["profile"] == "pooled" else {r["profile"]}
            )
            group = [
                x
                for x in raw
                if x["profile"] in profiles
                and x["method"] == r["method"]
                and x["metric"] == r["metric"]
            ]
            assert int(r["cases"]) == len(group)
            for field in ("observations", "tokens", "under10", "big", "severe"):
                assert int(r[field]) == sum(int(x[field]) for x in group)
            pct = 100 * sum(int(x["abs_error"]) for x in group) / int(r["tokens"])
            assert abs(float(r["wape"]) - pct) < 1e-6
            assert (
                abs(
                    float(r["avg_pct"])
                    - sum(float(x["wape_pct"]) for x in group) / len(group)
                )
                < 1e-6
            )
    print("calibration comparisons passed")


def domains():
    spec = metadata("adapt_domains.json")
    assert spec["packs"] == sha("adapt_packs.json")
    root = RESULTS / "domains"
    summary = index(rows(root, "summary"), "suite", "profile", "method")
    assert len(summary) == 3 * 5 * 10
    for name, details in spec["suites"].items():
        raw = rows(root, name)
        assert (
            len(index(raw, "profile", "method", "group"))
            == (details["groups"] + 1) * 50
        )
        groups = {}
        for row in raw:
            assert row["suite"] == name
            key = name, row["profile"], row["method"]
            if row["group"] == "all":
                assert (
                    summary[key] == row and int(row["observations"]) == details["kept"]
                )
            else:
                groups.setdefault(key, []).append(row)
            if row["method"] == "regular":
                assert int(row["abs_error"]) == int(row["different"]) == 0
        assert len(groups) == 50
        for key, values in groups.items():
            r = summary[key]
            for field in (
                "observations",
                "tokens",
                "abs_error",
                "signed_error",
                "different",
                "under10",
                "under5",
            ):
                assert int(r[field]) == sum(int(x[field]) for x in values)
            assert (
                abs(float(r["wape_pct"]) - 100 * int(r["abs_error"]) / int(r["tokens"]))
                < 1e-6
            )
    print("cross-domain checks", sum(s["kept"] for s in spec["suites"].values()) * 5)


def languages():
    train = metadata("language_inputs.json")
    assert (train["rows"], train["groups"], train["documents"], train["bytes"]) == (
        183222,
        249,
        17814,
        29188935,
    )
    labels = metadata("language_labels.json")
    assert labels["data"] == sha("language_inputs.json") and labels["encoders"] == sha(
        "truth.json"
    )
    assert len(set(labels["counts"].values())) == 5
    fits = metadata("language_fits.json")
    for k, name in {
        "input": "language_labels",
        "mixed": "adapt_mix",
        "agent": "adapt_fit",
        "regularizer": "adapt_prior",
    }.items():
        assert fits[k] == sha(name + ".json")
    spec = metadata("language_cases.json")
    assert spec["fit"] == sha("language_fits.json")
    assert spec["background"] == sha("adapt_inputs.json")
    assert spec["choice"] == "exact-all-4" and len(fits["candidates"]) == 16
    assert set(spec["packs"]) == {"standard", "balanced", spec["choice"]}
    assert len({h for p in spec["packs"].values() for h in p.values()}) == 15
    for key in ("standard", "balanced"):
        assert spec["packs"][key] == metadata("adapt_packs.json")["hashes"][key]
    terms = index(
        rows(RESULTS, "language_screen"), "panel", "profile", "metric", "method"
    )
    assert len(terms) == 1350
    assert {k[3] for k in terms} == {"standard", "balanced", *fits["candidates"]}
    folders = {
        "first": RESULTS,
        "second": RESULTS / "confirmation",
        "third": RESULTS / "residual",
        "fourth": RESULTS / "repetition",
        "updates32": RESULTS / "adapt32",
        "updates8": RESULTS / "adapt8",
    }
    prior = {
        k: index(rows(path, "accuracy"), "profile", "method", "metric")
        for k, path in folders.items()
    }
    control = index(rows(RESULTS / "domains", "summary"), "suite", "profile", "method")
    for (name, profile, metric, k), row in terms.items():
        total, error = int(row["tokens"]), int(row["abs_error"])
        assert abs(100 * error / total - float(row["wape_pct"])) < 1e-6
        assert int(row["severe"]) <= min(int(row["big"]), int(row["under10"]))
        if k in ("standard", "balanced"):
            stem = "fit_" if k == "balanced" else ""
            if name in prior:
                if stem and not name.startswith("updates"):
                    continue
                method = (
                    stem + "pair"
                    if metric == "end"
                    else "fit_roll"
                    if stem
                    else "rolling"
                )
                earlier = prior[name][profile, method, metric]
            else:
                assert metric == "other"
                earlier = control[name, profile, stem + "pair"]
            for col in (
                "tokens",
                "observations",
                "wape_pct",
                "bias_pct",
                "under10",
                "largest_under",
            ):
                assert row[col] == earlier[col]
    issues = spec["agents"]
    assert issues["eligible"] == 134 and sum(issues["projects"].values()) == 128
    assert issues["records"]["hash"] != issues["plain"]["hash"]
    root = RESULTS / "languages"
    checked = index(rows(root, "joined_controls"), "profile")
    assert len(checked) == 5
    for (i,), r in checked.items():
        assert r["reference"] == labels["counts"][i] and int(r["tocolo_differ"]) == 0
        assert int(r["observations"]) == train["documents"]
    assert int(checked["10",]["vs_qwen4"]) == 378
    paired_tests(spec, root, "language", control, terms)


def paired_tests(spec, root, prefix, control=None, terms=None):
    prospect = prefix == "prospect"
    n = 13 if prospect else 11
    for form in ("records", "plain"):
        checks(root / form)
        intervals([root / form], root / form)
    for name, suite in spec["suites"].items():
        truth = metadata(prefix + "_" + name + ".json")
        separate = truth["10"]["reference"] != truth["11"]["reference"]
        assert len({r["reference"] for r in truth.values()}) == 4 + int(separate)
        refs = rows(root, name + "_references")
        total = refs[0]
        assert total["group"] == "all" and len(refs) == 1 + suite["groups"]
        assert (int(total["different"]) > 0) == separate
        assert int(total["cases"]) == suite["cases"]
        for k in ("cases", "qwen35", "qwen4", "absolute", "different"):
            assert int(total[k]) == sum(int(r[k]) for r in refs[1:])
        for i in PROFILES:
            info = truth[str(i)]
            assert info["profile"] == i and info["selection"] == sha(
                prefix.upper() + ".md"
            )
            assert info["encoders"] == sha("truth.json") and info["corpus"] == sha(
                prefix + "_cases.json"
            )
        records = rows(root, name)
        table = index(records, "profile", "method", "group")
        assert table["10", "regular", "all"]["tokens"] == total["qwen35"]
        assert table["11", "regular", "all"]["tokens"] == total["qwen4"]
        assert len(table) == (1 + suite["groups"]) * 5 * n
        for r in records:
            assert r["suite"] == name
            assert (
                abs(100 * int(r["abs_error"]) / int(r["tokens"]) - float(r["wape_pct"]))
                < 1e-6
            )
            if r["method"] == "regular":
                assert int(r["different"]) == 0
            if r["group"] == "all":
                assert int(r["observations"]) == suite["cases"]
                parts = [
                    s
                    for (p, k, g), s in table.items()
                    if p == r["profile"] and k == r["method"] and g != "all"
                ]
                assert len(parts) == suite["groups"]
                for col in (
                    "tokens",
                    "observations",
                    "abs_error",
                    "signed_error",
                    "under10",
                    "under5",
                    "different",
                ):
                    assert sum(int(s[col]) for s in parts) == int(r[col])
    references = index(rows(root, "reference_differences"), "suite")
    totals = index(rows(root, "transfer"), "suite", "method", "pool")
    if prospect:
        assert len(references) == 6 and len(totals) == 2 * 6 * n
        assert {r[0] for r in references} == set(spec["suites"])
    else:
        assert len(references) == 7 and len(totals) == 2 * (3 * 3 + 4 * 11)
    prior = {"pair": "standard", "fit_pair": "balanced", "mixed_pair": spec["choice"]}
    for (name,), overview in references.items():
        if name in spec["suites"]:
            assert overview == dict(rows(root, name + "_references")[0], suite=name)
        else:
            for p, k in (("10", "qwen35"), ("11", "qwen4")):
                assert control[name, p, "regular"]["tokens"] == overview[k]
        obs = (
            [r for r in rows(root, name) if r["group"] == "all"]
            if name in spec["suites"]
            else []
        )
        for (suite, method, pool), r in totals.items():
            if name != suite:
                continue
            profiles = [str(i) for i in PROFILES if pool == "all_five" or i != 10]
            batch = (
                [o for o in obs if o["method"] == method and o["profile"] in profiles]
                if obs
                else [terms[name, p, "other", prior[method]] for p in profiles]
            )
            assert len(batch) == len(profiles)
            for k in ("observations", "tokens", "abs_error", "signed_error", "under10"):
                assert int(r[k]) == sum(int(b[k]) for b in batch)
            assert float(r["worst_profile_pct"]) == max(
                float(b["wape_pct"]) for b in batch
            )
            assert (
                abs(100 * int(r["abs_error"]) / int(r["tokens"]) - float(r["wape_pct"]))
                < 1e-6
            )
    print(prefix, "checks", sum(s["cases"] for s in spec["suites"].values()) * 5)


def augmented():
    lit = metadata("literal_inputs.json")
    assert lit["original"] == sha("adapt_inputs.json") and lit["serializer"] == sha(
        "language_cases.py"
    )
    assert (lit["issues"], lit["examples"], lit["bytes"]) == (1166, 14173, 33863088)
    assert metadata("literal_labels.json")["data"] == sha("literal_inputs.json")
    assert metadata("literal_fits.json")["parent"] == sha("language_fits.json")
    assert metadata("literal_fits.json")["targets"] == sha("literal_labels.json")
    assert metadata("density.json")["parent"] == sha("literal_fits.json")
    base = metadata("natural_inputs.json")
    assert (
        base["parent"] == sha("literal_fits.json")
        and sum(base["groups"].values()) == 25173
    )
    assert (base["languages"], base["groups"]["wiki"], base["bytes"]) == (
        233,
        19001,
        27792257,
    )
    assert metadata("natural_labels.json")["manifest"] == sha("natural_inputs.json")
    final = metadata("natural_fits.json")
    assert final["training"] == sha("natural_labels.json") and final["solver"] == sha(
        "density.json"
    )
    earlier = None
    for experiment, filename, baseline in (
        ("literal", "literal_fits.json", "exact-all-4"),
        ("density", "density.json", "relative-4"),
        ("natural", "natural_fits.json", "previous"),
    ):
        tables = metadata(filename)["tables"]
        assert len(tables) == 18 and all(len(t) == 5 for t in tables.values())
        raw = rows(RESULTS, experiment + "_screen")
        assert len(index(raw, "panel", "profile", "method", "metric")) == 19 * 5 * (
            8 * 2 + 7
        )
        summary = index(rows(RESULTS, experiment + "_summary"), "method")
        assert {k[0] for k in summary} == {baseline, *tables}
        if earlier:
            assert summary[baseline,] == dict(earlier, method=baseline)
        if experiment == "literal":
            earlier = summary["relative-4",]
        for (name,), result in summary.items():
            groups = {}
            for r in raw:
                if r["method"] != name:
                    continue
                m = r["metric"]
                label = (
                    r["panel"]
                    if m == "other"
                    else (
                        ("plain" if m == "delta" else "plain_final")
                        if r["panel"] == "plain"
                        else ("records" if m == "delta" else "final")
                    )
                )
                groups.setdefault(label, []).append(r)
            assert len(groups) == 11
            for key, values in groups.items():
                assert len(values) == (35 if key in ("records", "final") else 5)
                part = [x for x in values if x["profile"] != "10"]
                for field in ("under10", "severe"):
                    assert int(result[key + "_" + field]) == sum(
                        int(r[field]) for r in part
                    )
                assert int(result[key + "_largest"]) == max(
                    int(r["largest_under"]) for r in part
                )
                assert float(result[key + "_worst"]) == max(
                    float(r["wape_pct"]) for r in values
                )
                for suffix, field in (("", "abs_error"), ("_bias", "signed_error")):
                    n = sum(int(r["tokens"]) for r in part)
                    actual = 100 * sum(int(r[field]) for r in part) / n
                    assert abs(actual - float(result[key + suffix])) < 1e-6
    print("checked 54 additional fits")


def prospect():
    prior = metadata("language_cases.json")
    spec = metadata("prospect_cases.json")
    assert spec["fit"] == sha("natural_fits.json") and spec["background"] == sha(
        "language_cases.json"
    )
    assert spec["choice"] == "all4-1"
    assert spec["packs"] == {
        **prior["packs"],
        "all4-1": metadata("natural_fits.json")["tables"]["all4-1"],
    }
    a = spec["agents"]
    assert a["steps"] == 8 and a["eligible"] >= 128 and a["excluded_ids"] == 2062
    assert (
        sum(a["projects"].values()) == 128
        and a["sources"] != prior["agents"]["sources"]
    )
    assert a["records"]["hash"] != a["plain"]["hash"] and len(spec["suites"]) == 6
    paired_tests(spec, RESULTS / "prospect", "prospect")


def anchor():
    import statistics

    root = RESULTS / "anchor"
    cases = metadata("anchor_cases.json")
    truth = metadata("anchor_truth.json")
    assert cases["selection"] == sha("ANCHOR.md") and cases["profiles"] == sha(
        "prospect_cases.json"
    )
    assert (
        cases["steps"] == 4
        and cases["excluded"] == 2190
        and sum(cases["projects"].values()) == 93
    )
    assert truth["selection"] == sha("anchor_cases.json") and truth[
        "interpreter"
    ] == sha("anchor_truth.py")
    controls = index(rows(root, "controls"), "format", "profile")
    a = index(rows(root, "accuracy"), "format", "profile", "method", "metric")
    s = index(rows(root, "summary"), "format", "profiles", "method", "metric")
    paths = index(rows(root, "choices"), "format", "profile", "offset")
    floor = index(rows(root, "bound"), "format", "profiles", "metric")
    formats = ("records", "plain")
    assert len(controls) == 38 and len(paths) == 76 and len(floor) == 8
    methods = {i[2] for i in a} - {"named"}
    assert (
        len(methods) == 11
        and len(a) == (19 * 11 + 5) * 4 * 2
        and len(s) == (11 * 3 + 1) * 2 * 2
    )
    for f in formats:
        assert cases[f]["issues"] == 93
        profiles = list(truth["panels"][f])
        assert len(profiles) == 19 and set(map(str, PROFILES)) < set(profiles)
        for i in profiles:
            pin = controls[f, i]
            assert pin["reference"] == truth["panels"][f][i]
            assert int(pin["differences"]) == 0 and int(pin["requests"]) == 465
            for offset in ("0", "500"):
                assert (
                    sum(
                        int(paths[f, i, offset]["choice_" + j])
                        for j in ("0", "5", "11")
                    )
                    == 93
                )
            for k in methods | ({"named"} if int(i) in PROFILES else set()):
                for m in ("delta", "total", "end", "net"):
                    r = a[f, i, k, m]
                    assert int(r["observations"]) == (
                        372 if m in ("delta", "total") else 93
                    )
                    assert (
                        abs(
                            100 * int(r["abs_error"]) / int(r["tokens"])
                            - float(r["wape_pct"])
                        )
                        < 1e-6
                    )
                    assert int(r["severe"]) <= min(int(r["miss512"]), int(r["under10"]))
                    if m in ("delta", "net"):
                        assert pin["added_tokens"] == r["tokens"]
                assert a[f, i, k, "net"]["abs_error"] == a[f, i, k, "end"]["abs_error"]
                assert int(a[f, i, k, "end"]["tokens"]) == int(
                    pin["prefix_tokens"]
                ) + int(pin["added_tokens"])
        for n in (5, 14, 19):
            keep = [
                i for i in profiles if n == 19 or ((int(i) in PROFILES) == (n == 5))
            ]
            assert len(keep) == n
            for m in ("delta", "end"):
                if n != 14:
                    bound = floor[f, str(n), m]
                    assert (
                        abs(
                            float(bound["min_worst_wape"])
                            - 100 * int(bound["distance"]) / int(bound["tokens"])
                        )
                        < 1e-6
                    )
                    assert int(bound["tokens"]) == sum(
                        int(a[f, bound[j], "original", m]["tokens"])
                        for j in ("left", "right")
                    )
                for k in methods | ({"named"} if n == 5 else set()):
                    batch = [a[f, i, k, m] for i in keep]
                    r = s[f, str(n), k, m]
                    err = [float(x["wape_pct"]) for x in batch]
                    assert float(r["worst_wape"]) == max(err) and int(
                        r["passed"]
                    ) == sum(v <= 5 for v in err)
                    assert float(r["worst_wape"]) == float(
                        a[f, r["worst_profile"], k, m]["wape_pct"]
                    )
                    assert abs(float(r["median_wape"]) - statistics.median(err)) < 1e-6
                    for col in ("observations", "under10", "miss512", "severe"):
                        assert int(r[col]) == sum(int(x[col]) for x in batch)
                    assert int(r["largest_under"]) == max(
                        int(x["largest_under"]) for x in batch
                    )
    print("checked anchor", len(a), "rows")


def matched():
    panels = {
        "first": RESULTS,
        "confirmation": RESULTS / "confirmation",
        "integrated": RESULTS / "integrated",
        "residual": RESULTS / "residual",
        "repetition": RESULTS / "repetition",
        "adapt32": RESULTS / "adapt32",
        "prospect": RESULTS / "prospect" / "records",
    }
    all_rows = index(
        rows(RESULTS, "matched"), "panel", "profile", "operation", "writes", "method"
    )
    assert len(all_rows) == 660
    seen = set()
    for panel, folder in panels.items():
        for raw in rows(folder, "times"):
            op = raw.get("operation", "advance")
            if op == "seed":
                continue
            w = raw.get("writes", "1")
            key = panel, raw["profile"], op, w, raw["method"]
            r = all_rows[key]
            seen.add(key)
            expected = "regular" if op == "whole" else "stream"
            assert r["compared_with"] == expected
            assert r["metric"] == ("end" if op == "whole" else "delta")
            base = all_rows[key[:-1] + (expected,)]
            for k in ("ns", "cpu_ns", "energy_nj", "noop_nj", "cycles", "instructions"):
                assert abs(float(raw[k]) * int(w) - float(r[k])) < 0.0001
            assert r["speed"] == raw["speed"] and r["quiet_speed"] == raw["quiet_speed"]
            if float(r["energy_nj"]):
                assert (
                    abs(
                        float(base["energy_nj"]) / float(r["energy_nj"])
                        - float(r["energy_ratio"])
                    )
                    <= 0.000006
                )
            assert int(r["items"]) == int(r["histories"]) * (
                1 if op == "whole" else 32 if panel == "adapt32" else 8
            )
            assert r["tokens"] == base["tokens"] and float(base["wape_pct"]) == 0
            assert int(r["passes"]) == int(
                float(r["speed"]) >= 10 and float(r["wape_pct"]) <= 5
            )
    assert seen == all_rows.keys()
    print("checked", len(seen), "matched costs and errors")


def families():
    p = metadata("family_labels.json")
    fit = metadata("family_fit.json")
    y = metadata("family_references.json")
    profiles = list(p["profiles"])
    assert p["plan"] == y["selection"] == sha("FAMILIES.md") and len(profiles) == 19
    assert fit["five"] == p["five"] == sha("natural_fits.json")
    assert fit["name"] == "all4-1" and fit["labels"] == sha("family_labels.json")
    assert y["earlier"] == sha("prospect_cases.json") and y["shorter"] == sha(
        "anchor_truth.json"
    )
    assert p["rows"] == 130706 and p["data"] == metadata("natural_fits.json")["data"]
    root = RESULTS / "families"
    training = index(rows(root, "training"), "profile")
    assert len(training) == 19 and len(fit["tables"]) == len(fit["original"]) == 19
    groups = metadata("prospect_cases.json")["suites"]
    extra = [i for i in profiles if int(i) not in PROFILES]
    assert len(extra) == 14 and len(y["labels"]) == 10
    for i in profiles:
        assert i in fit["tables"] and i in fit["original"]
        tr = training[i,]
        assert int(tr["examples"]) == p["rows"] and tr["counts"] == p["profiles"][i]
        assert int(tr["matched_config_differences"]) == 0
        assert (int(tr["configuration_differences"]) > 0) == (i == "10")
        assert int(tr["previous"]) == int(i not in extra)
        if int(i) in PROFILES:
            assert (
                fit["tables"][i]
                == metadata("prospect_cases.json")["packs"]["all4-1"][i]
            )
    a = index(rows(root, "accuracy"), "collection", "profile", "method", "metric")
    parts = {}
    for r in rows(root, "groups"):
        key = (r["collection"], r["profile"], r["method"], r["metric"])
        assert key in a and key[0] in groups
        assert r["group"] not in parts.setdefault(key, {})
        parts[key][r["group"]] = r
        for field, target in (("wape_pct", "abs_error"), ("bias_pct", "signed_error")):
            assert abs(100 * int(r[target]) / int(r["tokens"]) - float(r[field])) < 1e-6
    summaries = index(
        rows(root, "summary"), "collection", "profiles", "method", "metric"
    )
    assert len(a) == 19 * (4 * 8 * 4 + 6 * 4) and len(summaries) == 3 * (3 * 4 + 6)
    for (k, i, m, metric), r in a.items():
        assert i in y["labels"][k] and metric in ("delta", "net", "total", "end")
        assert int(r["severe"]) <= min(int(r["miss512"]), int(r["under10"]))
        assert (
            abs(100 * int(r["abs_error"]) / int(r["tokens"]) - float(r["wape_pct"]))
            < 1e-6
        )
        if k in groups:
            assert metric == "end" and int(r["observations"]) == groups[k]["cases"]
            detail = parts[k, i, m, metric]
            assert len(detail) == groups[k]["groups"]
            for name in (
                "abs_error",
                "signed_error",
                "tokens",
                "observations",
                "different",
                "under5",
                "under10",
                "miss512",
                "severe",
            ):
                assert int(r[name]) == sum(int(x[name]) for x in detail.values())
            for tag, item in detail.items():
                regular = parts[k, i, "regular", metric][tag]
                for name in ("tokens", "observations"):
                    assert item[name] == regular[name]
        else:
            n, t = (93, 4) if k.startswith("short_") else (128, 8)
            assert int(r["observations"]) == n * (
                t if metric in ("delta", "total") else 1
            )
        if m in ("regular", "stream"):
            assert int(r["different"]) == 0
        assert r["tokens"] == a[k, i, "regular", metric]["tokens"]
    for (k, n, m, metric), r in summaries.items():
        selected = {"5": list(map(str, PROFILES)), "14": extra, "19": profiles}[n]
        prior = {"dual_pair": "pair", "dual_roll": "rolling"}[m]
        old = [a[k, i, prior, metric] for i in selected]
        new = [a[k, i, m, metric] for i in selected]
        for label, data in (("before", old), ("after", new)):
            for col in ("under10", "miss512", "severe"):
                assert int(r[label + "_" + col]) == sum(int(x[col]) for x in data)
            assert int(r[label + "_largest"]) == max(
                int(x["largest_under"]) for x in data
            )
            w = (
                100
                * sum(int(x["abs_error"]) for x in data)
                / sum(int(x["tokens"]) for x in data)
            )
            assert abs(float(r[label + "_wape"]) - w) < 1e-6
        assert int(r["passed"]) == sum(float(x["wape_pct"]) <= 5 for x in new)
        assert int(r["improved"]) == sum(
            int(b["abs_error"]) < int(b0["abs_error"]) for b0, b in zip(old, new)
        )
        assert int(r["up025"]) == sum(
            float(b["wape_pct"]) - float(b0["wape_pct"]) > 0.25
            for b0, b in zip(old, new)
        )
        assert r["worst_wape"] == a[k, r["worst_profile"], m, metric]["wape_pct"]
        assert float(r["worst_wape"]) == max(float(x["wape_pct"]) for x in new)
    print("checked families", len(a), "rows")


def search():
    cases = metadata("search_cases.json")
    y = metadata("search_truth.json")
    pred = metadata("search_predictions.json")
    assert cases["protocol"] == sha("SEARCH.md")
    assert cases["training"] == metadata("family_labels.json")["data"]
    assert cases["packs"] == pred["pack"] == sha("family_fit.json")
    assert (
        cases["steps"] == 8
        and cases["eligible"] == 269
        and cases["excluded_training"] == 0
    )
    assert y["selection"] == sha("search_cases.json") and pred["reference"] == sha(
        "search_truth.json"
    )
    assert y["hf_controls"] == sha("truth.json")
    profiles = list(metadata("family_labels.json")["profiles"])
    assert len(profiles) == 19 and len(pred["modes"]) == 12
    root = RESULTS / "search"
    ctl = index(rows(root, "controls"), "collection", "profile")
    err = index(rows(root, "accuracy"), "collection", "profile", "method", "metric")
    intervals = index(rows(root, "intervals"), "collection", "new", "metric", "summary")
    limits = index(
        rows(root, "budgets"),
        "collection",
        "profile",
        "operation",
        "method",
        "budget",
        "reserve_pct",
    )
    assert len(ctl) == 38 and len(err) == 38 * 12 * 4 and len(intervals) == 24
    assert len(limits) == 38 * len(CAPS) * len(RESERVES) * 11
    for k in ("plain", "records"):
        assert cases[k]["sizes"]["issues"] == 128
        assert set(y["counts"][k]) == set(pred["output"][k]) == set(profiles)
        assert set(y["ids"][k]) == set(map(str, PROFILES))
        for i in profiles:
            control = ctl[k, i]
            assert int(control["boundaries"]) == 1152
            assert (
                int(control["full_differences"])
                == int(control["stream_differences"])
                == 0
            )
            assert int(control["tokenizers_id_checks"]) == 1152 * int(
                int(i) in PROFILES
            )
            assert control["reference"] == y["counts"][k][i]
            for method in pred["modes"]:
                for m in ("delta", "net", "end", "total"):
                    r = err[k, i, method, m]
                    assert int(r["observations"]) == (
                        1024 if m in ("delta", "total") else 128
                    )
                    assert int(r["severe"]) <= min(int(r["miss512"]), int(r["under10"]))
                    assert r["tokens"] == err[k, i, "regular", m]["tokens"]
                    if method in ("stream", "regular"):
                        assert int(r["different"]) == 0
                    if method == "dual_auto" and m in ("delta", "net"):
                        assert r["abs_error"] == err[k, i, "dual_roll", m]["abs_error"]
                    for field, total in (
                        ("wape_pct", "abs_error"),
                        ("bias_pct", "signed_error"),
                    ):
                        assert (
                            abs(
                                float(r[field]) - 100 * int(r[total]) / int(r["tokens"])
                            )
                            < 1e-6
                        )
    for (k, method, m, title), r in intervals.items():
        assert int(r["questions"]) == 128 and int(r["resamples"]) == 10000
        old = sum(int(err[k, i, r["old"], m]["abs_error"]) for i in profiles)
        new = sum(int(err[k, i, method, m]["abs_error"]) for i in profiles)
        d = {"old": old, "new": new, "change": new - old}[title]
        t = sum(int(err[k, i, method, m]["tokens"]) for i in profiles)
        assert d == int(r["difference"]) and t == int(r["tokens"])
        assert abs(100 * d / t - float(r["pct"])) < 1e-6
        assert float(r["lower"]) <= float(r["upper"])
    for (k, i, op, method, budget, reserve), r in limits.items():
        assert int(budget) in CAPS and int(reserve) in RESERVES
        ref = "regular" if op == "whole" else "stream"
        true = limits[k, i, op, ref, budget, reserve]
        n, c, v, miss = [
            int(r[f]) for f in ("decisions", "overflows", "verified", "missed")
        ]
        assert 0 <= miss <= c <= n and c - miss <= v <= n - miss
        assert n == int(true["decisions"]) and c == int(true["overflows"])
        if op == "whole":
            assert n == 128
        if method == ref:
            assert miss == 0
        if int(reserve):
            prev = str(RESERVES[RESERVES.index(int(reserve)) - 1])
            before = limits[k, i, op, method, budget, prev]
            assert int(before["missed"]) >= miss and int(before["verified"]) <= v
    print("checked search", len(ctl), "controls", len(err), "accuracy rows")


def tail():
    train = metadata("tail_training.json")
    held = metadata("tail_cases.json")
    extra = metadata("tail_labels.json")
    fit = metadata("tail_fits.json")
    choice = metadata("tail_choice.json")
    test = metadata("tail_references.json")
    final = metadata("tail_predictions.json")
    root = RESULTS / "tail"
    assert train["plan"] == sha("TAIL.md") and train["sources"] == sha(
        "tail_sources.json"
    )
    assert train["family"] == fit["control"] == sha("family_fit.json")
    assert train["coding"] == sha("prospect_cases.json") and train["search"] == sha(
        "search_cases.json"
    )
    assert sum(train["counts"].values()) == 3982 and held["heldout"]["eligible"] == 141
    assert held["training"] == extra["sources"] == sha("tail_training.json")
    assert choice["reservation"] == test["sources"] == sha("tail_cases.json")
    assert choice["fit"] == sha("tail_fits.json") and fit["calibration"] == sha(
        "tail_labels.json"
    )
    assert final["reference"] == sha("tail_references.json")
    assert final["selection"] == test["choice"] == sha("tail_choice.json")
    assert final["worker"] == test["worker"] == extra["worker"]
    assert choice["screen"] == sha("results/tail/screen.csv") and choice["all"] == sha(
        "results/tail/development.csv"
    )
    profiles = set(metadata("family_labels.json")["profiles"])
    assert profiles == set(extra["counts"]["train"])
    assert len(fit["tables"]) == 9
    for p in fit["tables"].values():
        assert set(p) == profiles
    control = "w0-b1"
    chosen = choice["choice"]
    assert fit["tables"][control] == metadata("family_fit.json")["tables"]
    dev = rows(root, "development")
    screen = index(rows(root, "screen"), "variant")
    assert len(dev) == len(index(dev, "group", "profile", "variant", "metric")) == 1900
    base = screen[control,]
    valid = []
    for (k,), r in screen.items():
        other = [
            v
            for v in dev
            if v["variant"] == k and v["group"] not in ("records", "plain")
        ]
        assert (
            len(other) == 114 and sum(int(v["observations"]) for v in other) == 387657
        )
        assert int(r["passed"]) == sum(float(v["wape"]) <= 5 for v in other)
        assert int(r["under"]) == sum(int(v["under10"]) for v in other)
        assert int(r["over"]) == sum(int(v["over10"]) for v in other)
        assert float(r["worst"]) == max(float(v["wape"]) for v in other)
        stable = float(r["text_wape"]) <= float(base["text_wape"]) + 0.1
        for g, m in product(["records", "plain"], ["delta", "end"]):
            a = [
                v
                for v in dev
                if v["variant"] == k and v["group"] == g and v["metric"] == m
            ]
            assert len(a) == 19
            col = g + "_" + m
            w = 100 * sum(int(v["error"]) for v in a) / sum(int(v["tokens"]) for v in a)
            assert abs(w - float(r[col])) < 1e-6
            assert float(r[col + "_max"]) == max(float(v["wape"]) for v in a)
            stable = (
                stable
                and float(r[col]) <= float(base[col]) + 0.1
                and float(r[col + "_max"]) < 2
            )
        good = (
            stable
            and int(r["passed"]) == 114
            and 5 * int(r["under"]) <= 4 * int(base["under"])
            and 10 * int(r["over"]) <= 11 * int(base["over"])
        )
        assert int(r["stable"]) == stable and int(r["pass"]) == good
        if k in fit["tables"] and k != control and stable:
            valid.append(r)
    winners = [r for r in valid if int(r["pass"])]
    assert choice["passed"] == bool(winners)
    if winners:
        best = min(winners, key=lambda r: (int(r["under"]), float(r["text_wape"])))
    else:
        best = min(valid, key=lambda r: (-int(r["passed"]), int(r["under"])))
    assert chosen == best["variant"]
    data = rows(root, "test")
    assert (
        len(data)
        == len(index(data, "group", "profile", "variant", "metric"))
        == 19 * 6 * 4
    )
    for r in data:
        g, i = r["group"], r["profile"]
        assert i in test["counts"][g] and i in final["output"][g]
        assert r["variant"] in ("original", "bytes4", control, chosen)
        n = (
            held[g]["n"]
            if g in ("acl", "cmrc")
            else 128 * (8 if r["metric"] == "delta" else 1)
        )
        assert n == int(r["observations"])
    summaries = index(rows(root, "summary"), "group", "variant", "metric")
    assert len(summaries) == 28
    for (g, k, m), r in summaries.items():
        names = ("cmrc", "acl") if g == "combined" else (g,)
        a = [
            v
            for v in data
            if v["group"] in names and v["variant"] == k and v["metric"] == m
        ]
        assert len(a) == int(r["pairs"]) == 19 * len(names)
        assert int(r["passed"]) == sum(float(v["wape"]) <= 5 for v in a)
        for f in (
            "observations",
            "tokens",
            "error",
            "bias",
            "under10",
            "over10",
            "under512",
        ):
            assert int(r[f]) == sum(int(v[f]) for v in a)
        assert float(r["worst_wape"]) == max(float(v["wape"]) for v in a)
        assert int(r["worst"]) == max(int(v["worst"]) for v in a)
        assert abs(float(r["wape"]) - 100 * int(r["error"]) / int(r["tokens"])) < 1e-6
    ci = index(rows(root, "intervals"), "group", "metric", "effect")
    assert len(ci) == 18
    for (g, m, key), r in ci.items():
        a = summaries[g, control, m]
        b = summaries[g, chosen, m]
        assert int(r["resamples"]) == 10000 and float(r["low"]) <= float(r["high"])
        v, d = ("error", "tokens") if key == "wape" else (key, "observations")
        assert int(r["denominator"]) == int(a[d]) == int(b[d])
        assert int(r["difference"]) == int(b[v]) - int(a[v])
        assert (
            abs(
                float(r["change_pp"])
                - 100 * int(r["difference"]) / int(r["denominator"])
            )
            < 1e-6
        )
    print("checked", len(dev), "development and", len(data), "new tail results")


def feedback():
    meta = metadata("feedback.json")
    for key, f in (
        ("protocol", "FEEDBACK.md"),
        ("source", "feedback.rs"),
        ("family", "family_references.json"),
        ("web", "search_truth.json"),
        ("web2", "tail_predictions.json"),
        ("choice", "tail_choice.json"),
    ):
        assert meta[key] == sha(f)
    root = RESULTS / "feedback"
    data = index(rows(root, "errors"), "panel", "format", "model", "metric", "rule")
    budgets = index(
        rows(root, "budgets"), "panel", "format", "model", "reports", "rule", "reserve"
    )
    assert len(data) == 20 * 3 * 6 and len(budgets) == 20 * 4 * 4
    count = 0
    allchecks = []
    for (p, k, m, g, r), row in data.items():
        assert p in ("coding", "short", "web", "web2") and k in ("plain", "records")
        assert m in (
            ("extra", "rolling", "bytes")
            if p in ("coding", "web2")
            else ("rolling", "bytes")
        )
        assert r in ("none", "updates", "freeze2", "no_prior", "extra32", "jump500")
        n, t = (93, 4) if p == "short" else (128, 8)
        assert (
            int(row["observations"])
            == n * 19 * {"delta": t, "later": t - 2, "net": 1}[g]
        )
        if g == "delta":
            count += int(row["observations"])
            if m == "rolling" and r == "updates":
                baseline = float(data[p, k, m, g, "none"]["wape"])
                allchecks.append(
                    float(row["wape"])
                    <= (baseline * 0.90 if p.startswith("web") else baseline + 0.1)
                )
        base = data[p, k, m, g, "none"]
        assert row["tokens"] == base["tokens"]
        assert (
            abs(100 * int(row["abs_error"]) / int(row["tokens"]) - float(row["wape"]))
            < 1e-6
        )
        assert (
            abs(float(row["wape"]) - float(base["wape"]) - float(row["change_pp"]))
            < 1.1e-6
        )
        assert float(row["low"]) <= float(row["high"])
        if r == "none":
            assert float(row["low"]) == float(row["high"]) == 0
        assert float(row["wape"]) <= float(row["worst_wape"])
        if g == "net":
            assert row["tokens"] == data[p, k, m, "delta", r]["tokens"]
    assert meta["forecasts"] == count == 2037408 and len(allchecks) == 8
    for (p, k, m, kind, rule, reserve), r in budgets.items():
        assert rule in ("none", "updates" if kind == "every" else "freeze2")
        assert (p, k, m, "delta", rule) in data and int(reserve) in (0, 1, 2, 5)
        exact = budgets[p, k, m, kind, "none", "0"]
        assert (
            r["decisions"] == exact["decisions"]
            and r["overflows"] == exact["overflows"]
        )
        n, c, v, miss = [
            int(r[f]) for f in ("decisions", "overflows", "verified", "missed")
        ]
        assert 0 <= miss <= c <= n and c - miss <= v <= n - miss
    print(
        "feedback checks",
        count,
        "average-error targets",
        sum(allchecks),
        "/",
        len(allchecks),
    )


def headroom():
    pins = metadata("headroom.json")
    for key, filename in [
        ("rust", "headroom.rs"),
        ("protocol", "HEADROOM.md"),
        ("inputs", "feedback.json"),
        ("tables", "family_fit.json"),
    ]:
        assert pins[key] == sha(filename)
    root = RESULTS / "headroom"
    labels = ("panel", "format", "rule")
    w = index(rows(root, "windows"), *labels)
    b = index(rows(root, "budgets"), *labels, "budget")
    names = (
        "bytes",
        "half",
        "quarter",
        "fresh",
        "reserve5",
        "reserve10",
        "whole1",
        "bytes_then_light",
        "half_then_light",
    )
    cases = tests = 0
    for g, k in product(("coding", "short", "web", "web2"), ("records", "plain")):
        n = 19 * (93 * 4 if g == "short" else 128 * 8)
        cases += n
        for name in names:
            a = w[g, k, name]
            assert int(a["updates"]) == n and a["growth"] == w[g, k, "fresh"]["growth"]
            count, s, top = [
                int(a[j]) for j in ("danger", "unsafe_slots", "max_shortfall")
            ]
            assert 0 <= count <= n and max(count, top) <= s <= count * top
            assert bool(count) == bool(top)
            assert int(a["excess_slots"]) >= 0
            for budget in map(str, CAPS):
                r = b[g, k, name, budget]
                base = b[g, k, "bytes", budget]
                for j in ("decisions", "crossings", "new_bytes", "request_bytes"):
                    assert r[j] == base[j]
                calls, crossings, light, full, miss, largest = [
                    int(r[j])
                    for j in (
                        "decisions",
                        "crossings",
                        "light",
                        "exact",
                        "missed",
                        "largest_miss",
                    )
                ]
                if name == "bytes":
                    tests += calls
                assert (
                    0 <= miss <= crossings <= calls <= n
                    and crossings - miss <= full <= calls - miss
                )
                assert (
                    miss <= count
                    and bool(miss) == bool(largest)
                    and 0 <= largest <= top
                )
                assert 0 <= int(r["exact_bytes"]) <= int(r["request_bytes"])
                assert 0 <= int(r["light_bytes"]) <= int(r["new_bytes"])
                assert bool(light) == bool(int(r["light_bytes"]))
                assert bool(full) == bool(int(r["exact_bytes"]))
                if name.endswith("_then_light"):
                    gate = b[g, k, name.split("_")[0], budget]
                    simple = b[g, k, "reserve10", budget]
                    assert light == int(gate["exact"]) and full <= min(
                        light, int(simple["exact"])
                    )
                    assert max(int(gate["missed"]), int(simple["missed"])) <= miss
                    assert miss <= int(gate["missed"]) + int(simple["missed"])
                elif name in ("bytes", "half", "quarter"):
                    assert light == 0
                else:
                    assert light == calls and r["light_bytes"] == r["new_bytes"]
    assert len(w) == 8 * len(names) and len(b) == len(CAPS) * len(w)
    assert cases == pins["cases"] == 130872
    print(
        "headroom", cases, "fresh predictions and", tests, "budget decisions per rule"
    )


def fixed_transfer():
    keys = ("panel", "format", "method")
    summary = index(rows(RESULTS / "fixed", "summary"), *keys)
    data = index(rows(RESULTS / "fixed", "accuracy"), *keys, "profile")
    names = ("pair", "fixed1", "fixed2", "fixed4")
    profiles = set(metadata("family_fit.json")["tables"])
    assert len(profiles) == 19 and len(summary) == 32 and len(data) == 608
    for group in product(
        ("coding", "short", "web", "web2"), ("records", "plain"), names
    ):
        a = summary[group]
        items = [data[(*group, p)] for p in profiles]
        for r in items:
            assert int(r["requests"]) == (93 if group[0] == "short" else 128)
            assert (
                r["tokens"] == data[group[0], group[1], "pair", r["profile"]]["tokens"]
            )
            for field in ("under10", "under512"):
                assert 0 <= int(r[field]) <= int(r["requests"])
            assert 0 <= int(r["worst"]) <= int(r["error"])
            assert (
                abs(100 * int(r["error"]) / int(r["tokens"]) - float(r["wape"])) <= 1e-6
            )
        for field in ("tokens", "requests", "error", "under10", "under512"):
            assert int(a[field]) == sum(int(r[field]) for r in items)
        assert int(a["passed"]) == sum(float(r["wape"]) <= 5 for r in items)
        assert float(a["worst_wape"]) == max(float(r["wape"]) for r in items)
        assert int(a["worst"]) == max(int(r["worst"]) for r in items)
        assert abs(100 * int(a["error"]) / int(a["tokens"]) - float(a["wape"])) <= 1e-6
    print("fixed samples", len(data), "comparisons across", len(profiles), "profiles")


def sparse_transfer():
    root = RESULTS / "sparse"
    keys = ("panel", "format", "method")
    summary = index(rows(root, "summary"), *keys)
    data = index(rows(root, "accuracy"), *keys, "profile")
    previous = index(
        [
            r
            for r in rows(RESULTS / "feedback", "errors")
            if (r["model"], r["metric"], r["rule"]) == ("rolling", "delta", "none")
        ],
        "panel",
        "format",
    )
    names = ("rolling", "three", "none_two_2", "none_four_3", "none_four_4")
    profiles = set(metadata("family_fit.json")["tables"])
    assert len(summary) == 40 and len(data) == 760 and len(previous) == 8
    fields = (
        "observations",
        "tokens",
        "abs_error",
        "under10",
        "over10",
        "under512",
        "severe",
    )
    for group in product(
        ("coding", "short", "web", "web2"), ("records", "plain"), names
    ):
        a = summary[group]
        items = [data[(*group, p)] for p in profiles]
        failed = 0
        for r in items:
            control = data[(*group[:2], "rolling", r["profile"])]
            assert r["tokens"] == control["tokens"]
            n = int(r["observations"])
            assert n == (372 if group[0] == "short" else 1024)
            assert 0 <= int(r["severe"]) <= int(r["under512"]) <= n
            assert int(r["severe"]) <= int(r["under10"]) <= n - int(r["over10"])
            assert 0 <= int(r["worst"]) <= int(r["abs_error"])
            assert (
                abs(100 * int(r["abs_error"]) / int(r["tokens"]) - float(r["wape"]))
                <= 1e-6
            )
            failed += float(control["wape"]) <= 5 < float(r["wape"])
        assert int(a["new_failures"]) == failed
        assert int(a["passed"]) == sum(float(r["wape"]) <= 5 for r in items)
        assert float(a["worst_wape"]) == max(float(r["wape"]) for r in items)
        assert int(a["worst"]) == max(int(r["worst"]) for r in items)
        for f in fields:
            assert int(a[f]) == sum(int(r[f]) for r in items)
        assert (
            abs(100 * int(a["abs_error"]) / int(a["tokens"]) - float(a["wape"])) <= 1e-6
        )
        if group[2] == "rolling":
            old = previous[group[:2]]
            for f in (*fields[:-1], "wape", "worst_wape", "worst"):
                assert a[f] == old[f]
    print("sparse updates", len(data), "comparisons across", len(profiles), "profiles")


def arrival():
    """Check each timing row and apply the fixed first-pass selection rules."""
    from statistics import median

    root = RESULTS / "arrival"
    profiles = ("0", "5", "8", "11")
    panels = {
        "wide": ("k112", "k224", "k320", "k448"),
        "search": ("web", "web2"),
        "small": ("k48", "k80"),
        "coding": ("coding",),
    }
    methods = (
        "regular",
        "sampled",
        "sample1024",
        "bytes4",
        "pair128",
        "stage",
        "lane",
        "endpoints",
        "queue",
        "stage_if",
        "edges_if",
    )
    inputs = index(rows(root, "inputs"), "group")
    groups = {g for panel in panels.values() for g in panel}
    assert set(inputs) == {(g,) for g in groups}
    (load,) = rows(root, "guard")
    assert int(load["accepted"]) == 396 and int(load["discarded"]) >= 0
    assert int(load["builders_peak"]) == int(load["other_tests_peak"]) == 0
    assert float(load["pre_peak"]) <= 0.15 and float(load["background_peak"]) <= 0.18
    assert float(load["max_gap_s"]) <= 0.60
    keys = ("group", "profile", "method")
    costs = index(rows(root, "arrival_first"), *keys)
    sensitivity = index(rows(root, "sensitivity"), *keys)
    assert len(costs) == len(sensitivity) == 396
    for g, p, m in product(groups, profiles, methods):
        case = inputs[g,]
        if g.startswith("k"):
            size = int(g[1:]) * 1024
            assert size - 3 <= int(case["min_bytes"]) <= int(case["max_bytes"]) <= size
            assert int(case["n"]) == 16
            assert int(case["grouped"]) == (16 if g in panels["wide"] else 0)
        else:
            assert int(case["n"]) == 32 and 0 <= int(case["grouped"]) <= 32
        r = costs[g, p, m]
        s = sensitivity[g, p, m]
        assert r["n"] == case["n"] and int(r["rotations"]) == int(s["trials"]) == 11
        assert int(r["first_reps"]) == (1024 if m == "bytes4" else 1)
        assert s["all_ns"] == r["first_ns"] and s["all_ratio"] == r["first_ns_ratio"]
        assert 0 <= int(s["quiet"]) <= 11
        assert bool(s["quiet_ns"]) == bool(s["quiet_ratio"]) == (int(s["quiet"]) >= 3)
        if m == "regular":
            assert float(r["wape"]) == 0
        if m in methods[5:]:
            assert r["wape"] == costs[g, p, "pair128"]["wape"]
        for phase, metric in product(
            ("first", "pressure", "reuse"), ("ns", "energy_nj")
        ):
            field = phase + "_" + metric
            value = float(r[field])
            assert math.isfinite(value) and value > 0
            factor = float(costs[g, p, "regular"][field]) / value
            assert math.isclose(
                factor, float(r[field + "_ratio"]), rel_tol=2e-5, abs_tol=2e-5
            )

    def fraction(panel, method, field, reference="pair128"):
        return [
            float(costs[g, p, method][field]) / float(costs[g, p, reference][field])
            for g, p in product(panels[panel], profiles)
        ]

    passed = []
    for method in methods[-2:]:
        eligible = True
        for panel in panels:
            times = fraction(panel, method, "first_ns")
            energy = fraction(panel, method, "first_energy_nj")
            wins = sum(t < 1 for t in times)
            if panel in ("wide", "search"):
                eligible &= (
                    median(times) <= 0.85
                    and median(energy) <= 1
                    and wins >= 0.75 * len(times)
                )
            else:
                eligible &= max(median(times), median(energy)) <= 1.05
            print(
                method,
                panel,
                f"{wins}/{len(times)} faster, "
                f"{1 - median(times):.1%} time saved, {1 - median(energy):.1%} energy saved",
            )
        if eligible:
            passed.append(method)
    if len(passed) == 2:
        relative = median(fraction("search", "edges_if", "first_ns", "stage_if"))
        choice = "edges_if" if relative < 0.95 else "stage_if"
    else:
        choice = passed[0] if passed else "pair128"
    print("First-pass candidate for linked checks", choice)
    return choice


def staging(study, rotations):
    """Apply the linked-library test rules from STAGED.md and SCALED.md."""
    from statistics import median

    root = RESULTS / study
    parity = index(rows(root, "parity"), "profile")
    exact = set(metadata("family_labels.json")["profiles"])
    assert set(parity) == {(p,) for p in exact} and len(exact) == 19
    for row in parity.values():
        assert int(row["natural"]) == 96 and int(row["stress"]) == 105
        assert int(row["controls"]) == 1268 and int(row["equal"]) == 1469
        assert len(bytes.fromhex(row["counts"])) == 32
    print(
        study,
        "linked comparisons across 19 profiles",
        sum(int(r["equal"]) for r in parity.values()),
    )

    (guard,) = rows(root, "guard")
    assert guard["stage"] == f"agentlab/{study}/first"
    assert int(guard["accepted"]) == 56 * rotations and int(guard["discarded"]) >= 0
    assert int(guard["builders_peak"]) == int(guard["other_tests_peak"]) == 0
    assert float(guard["pre_peak"]) <= 0.15 and float(guard["background_peak"]) <= 0.18
    assert float(guard["max_gap_s"]) <= 0.60

    panels = {
        "unsampled": ("size256", "size4096"),
        "close": ("size16384", "size65536", "k48", "k56"),
        "wide": ("k72", "k88", "k104", "k224", "k288"),
        "coding": ("coding",),
        "search": ("search", "literal"),
    }
    sizes = {"size256": 512, "size4096": 512, "size16384": 128, "size65536": 32}
    profiles = ("0", "5", "8", "11")
    costs = index(rows(root, "times"), "group", "profile")
    groups = {g for panel in panels.values() for g in panel}
    assert set(costs) == set(product(groups, profiles)) and len(costs) == 56
    for (group, _), row in costs.items():
        assert int(row["n"]) == sizes.get(group, 12 if group.startswith("k") else 32)
        assert (
            int(row["rotations"]) == rotations and 0 <= int(row["quiet"]) <= rotations
        )
        for method in ("before", "after"):
            quiet = row[f"{method}_quiet_ns"]
            assert bool(quiet) == (int(row["quiet"]) >= 3)
            if quiet:
                assert math.isfinite(float(quiet)) and float(quiet) > 0
            for phase, field in product(
                ("first", "pressure", "reuse"),
                ("ns", "energy_nj", "cpu_ns", "instructions", "cycles"),
            ):
                x = float(row[f"{method}_{phase}_{field}"])
                assert math.isfinite(x) and x > 0
            for field in ("setup_ns", "second_ns", "third_ns"):
                assert float(row[f"{method}_{field}"]) > 0

    def ratios(panel, field, data=costs):
        return [
            float(data[g, p]["after_" + field]) / float(data[g, p]["before_" + field])
            for g, p in product(panels[panel], profiles)
            if data[g, p]["before_" + field]
        ]

    def meets_cost_rule(panel, time, energy):
        wins = sum(x < 1 for x in time)
        if panel in ("wide", "search"):
            return (
                median(time) <= 0.85
                and wins >= 0.75 * len(time)
                and median(energy) <= 1.0
            )
        return max(median(time), median(energy)) <= 1.05

    passed = True
    for panel in panels:
        time = ratios(panel, "first_ns")
        energy = ratios(panel, "first_energy_nj")
        quiet = ratios(panel, "quiet_ns")
        wins = sum(x < 1 for x in time)
        ok = meets_cost_rule(panel, time, energy)
        passed &= ok
        saved = f"{1 - median(quiet):.1%}" if quiet else "unknown"
        print(
            panel,
            "pass" if ok else "fail",
            f"{wins}/{len(time)} faster, {1 - median(time):.1%} time saved, "
            f"{1 - median(energy):.1%} energy saved, "
            f"{saved} time saved on {len(quiet)} quiet pairs",
        )
    if study == "scaled":

        def instruction_ratio(data):
            values = ratios("close", "first_instructions", data) + ratios(
                "wide", "first_instructions", data
            )
            assert len(values) == 36
            return median(values)

        prior = index(rows(RESULTS / "staging", "times"), "group", "profile")
        current, previous = [instruction_ratio(d) for d in (costs, prior)]
        passed &= current < previous
        print(
            f"Median instruction ratios, original copy {previous:.4f}, new {current:.4f}"
        )
        orders = rows(root, "order")
        assert len(orders) == 2 * len(costs)
        by_order = []
        for first in ("before", "after"):
            half = index([r for r in orders if r["first"] == first], "group", "profile")
            by_order.append(half)
            assert set(half) == set(costs)
            for r in half.values():
                assert int(r["rotations"]) * 2 == rotations
                for method, metric in product(("before", "after"), ("ns", "energy_nj")):
                    x = float(r[f"{method}_{metric}"])
                    assert math.isfinite(x) and x > 0
            for panel in panels:
                time = ratios(panel, "ns", half)
                energy = ratios(panel, "energy_nj", half)
                ok = meets_cost_rule(panel, time, energy)
                print(
                    first,
                    "first",
                    panel,
                    "pass" if ok else "fail",
                    f"{1 - median(time):.1%} time saved, {1 - median(energy):.1%} energy saved",
                )
        for panel in panels:
            for metric in ("ns", "energy_nj"):
                a, b = [ratios(panel, metric, half) for half in by_order]
                balanced = median(math.sqrt(x * y) for x, y in zip(a, b, strict=True))
                print(
                    "Secondary calculation by launch order",
                    panel,
                    metric,
                    f"after/before {balanced:.4f}",
                )
    print("Keep grouped reads" if passed else "Keep the previous implementation")
    return passed


def placebo():
    """Two identical processes test the effect of alternating labels."""
    from statistics import median

    root = RESULTS / "placebo"
    profiles = ("0", "5", "8", "11")
    panels = {
        "unsampled": ("size256", "size4096"),
        "64 KiB": ("size65536",),
        "search": ("search",),
    }
    (r,) = rows(root, "guard")
    assert r["stage"] == "agentlab/placebo/first"
    assert int(r["accepted"]) == 256 and int(r["discarded"]) >= 0
    assert int(r["builders_peak"]) == int(r["other_tests_peak"]) == 0
    assert float(r["pre_peak"]) <= 0.15 and float(r["background_peak"]) <= 0.18
    assert float(r["max_gap_s"]) <= 0.60
    pairs = index(rows(root, "pairs"), "group", "profile", "field")
    fields = ("ns", "energy_nj", "cycles", "instructions")
    assert set(pairs) == set(
        product({g for panel in panels.values() for g in panel}, profiles, fields)
    )
    for r in pairs.values():
        assert int(r["rotations"]) == 16
        for key in ("first", "second", "a_both", "b_both", "a_a", "a_b", "b_a", "b_b"):
            v = float(r[key])
            assert math.isfinite(v) and v > 0
    for name, groups in panels.items():
        for field in fields:
            data = [pairs[g, p, field] for g, p in product(groups, profiles)]

            def relative(x, y, data=data):
                return [float(r[x]) / float(r[y]) for r in data]

            direct = median(relative("b_both", "a_both"))
            launch = median(relative("second", "first"))
            stratified = median(
                math.sqrt(x * y)
                for x, y in zip(
                    relative("b_a", "a_a"), relative("b_b", "a_b"), strict=True
                )
            )
            print(
                name,
                field,
                f"B/A {direct:.4f}, second/first {launch:.4f}, by order {stratified:.4f}",
            )


def request_costs():
    """Compare first and individual calls on the same 96 serialized requests."""
    root = RESULTS / "request"
    panels = ("coding", "search", "search2")
    profiles = ("0", "5", "8", "11")
    methods = ("regular", "sampled", "pair128", "chars4", "bytes4", "hf")
    inputs = index(rows(root, "inputs"), "group")
    assert set(inputs) == set(product(panels))
    for r in inputs.values():
        assert int(r["n"]) == 32
        assert (
            0 < int(r["min_bytes"]) <= float(r["median_bytes"]) <= int(r["max_bytes"])
        )
    keys = ("group", "profile", "method")
    acc = index(rows(root, "accuracy"), *keys)
    primary = index(rows(root, "request_first"), *keys)
    quiet = index(rows(root, "sensitivity"), *keys)
    assert (
        set(primary)
        == set(acc)
        == set(quiet)
        == set(product(panels, profiles, methods))
    )
    passes = 0
    for (g, p, k), r in primary.items():
        a = acc[g, p, k]
        q = quiet[g, p, k]
        assert int(a["n"]) == int(r["n"]) == 32
        assert int(r["rotations"]) == int(q["trials"]) == 12
        assert int(r["first_reps"]) == (1024 if k == "bytes4" else 1)
        assert q["all_ns"] == r["first_ns"] and q["all_ratio"] == r["first_ns_ratio"]
        assert 0 <= int(q["quiet"]) <= 12
        assert bool(q["quiet_ns"]) == bool(q["quiet_ratio"]) == (int(q["quiet"]) >= 3)
        assert a["tokens"] == acc[g, p, "regular"]["tokens"]
        y = int(a["tokens"])
        error = int(a["absolute"])
        assert y > 0 and error >= abs(int(a["signed"]))
        assert round(100 * error / y, 5) == float(a["wape"]) == float(r["wape"])
        assert 0 <= int(a["outside10"]) <= int(a["outside5"]) <= 32
        if k in ("regular", "hf"):
            assert error == 0
        if k == "sampled":
            assert 0 <= int(a["exact_fallback"]) <= 32
        else:
            assert not a["exact_fallback"]
        for phase, metric in product(
            ("first", "pressure", "reuse"), ("ns", "energy_nj")
        ):
            field = phase + "_" + metric
            v = float(r[field])
            assert math.isfinite(v) and v > 0
            ratio = float(primary[g, p, "regular"][field]) / v
            assert math.isclose(
                ratio, float(r[field + "_ratio"]), rel_tol=1e-5, abs_tol=1e-5
            )
        if k == "pair128":
            passes += int(20 * error <= y and float(r["first_ns_ratio"]) >= 10)

    isolated = index(rows(root, "request_isolated"), *keys, "mib")
    wins = index(rows(root, "wins"), *keys, "mib")
    assert (
        set(wins)
        == set(isolated)
        == set(product(panels, profiles, methods[:4], ("0", "32")))
    )
    for (g, p, k, mib), r in isolated.items():
        assert int(r["n"]) == 32 and int(r["rotations"]) == 4
        assert float(r["mean_ns"]) > 0 and 0 < float(r["median_ns"]) <= float(
            r["p95_ns"]
        )
        w = wins[g, p, k, mib]
        for base in ("regular", "sampled"):
            assert 0 <= int(w["tenfold_" + base]) <= int(w["faster_" + base]) <= 32
            assert float(w["vs_" + base]) > 0
            if k == base:
                assert float(w["vs_" + base]) == 1 and int(w["faster_" + base]) == 0
    g = index(rows(root, "guard"), "stage")
    assert len(g) == 2
    for stage, target in (("first", 144), ("isolated", 48)):
        r = g["agentlab/request/" + stage,]
        assert int(r["accepted"]) == target and int(r["discarded"]) >= 0
        assert int(r["builders_peak"]) == int(r["other_tests_peak"]) == 0
        assert float(r["pre_peak"]) <= 0.15 and float(r["background_peak"]) <= 0.18
        assert float(r["max_gap_s"]) <= 0.60
    print(
        f"Long requests, {passes}/12 at 10x and 5%, {len(isolated)} per-call summaries"
    )


def decisions(accuracy_only):
    info = metadata("decisions.json")
    for k, f in [
        ("protocol", "DECISIONS.md"),
        ("preview", "headroom.json"),
        ("source", "decision.rs"),
        ("setup", "decision.py"),
        ("tables", "family_fit.json"),
        ("lock", "Cargo.lock"),
    ]:
        assert info[k] == sha(f)
    root = RESULTS / "decisions"
    keys = ("panel", "profile", "method")
    paths = index(rows(root, "paths"), *keys)
    methods = info["methods"]
    assert len(paths) == 110 and len(methods) == 11
    assert info["budgets"] == {"coding": 32768, "web": 65536}
    counts = 0
    for p, i in product(info["budgets"], map(str, PROFILES)):

        def result(k, f, p=p, i=i):
            return int(paths[p, i, k][f])

        for k in methods:
            r = paths[p, i, k]
            for f in (
                "histories",
                "decisions",
                "crossings",
                "different_counts",
                "max_join_error",
            ):
                assert int(r[f]) == result("stream", f)
            n = int(r["decisions"])
            assert 0 < int(r["histories"]) <= n <= 8 * int(r["histories"])
            assert int(r["budget"]) == info["budgets"][p]
            assert 0 <= int(r["missed"]) <= int(r["crossings"]) <= n
            assert 0 <= int(r["false_alarm"]) <= n - int(r["crossings"])
            assert 0 <= int(r["full"]) + int(r["added"]) <= n
            assert int(r["light"]) == (
                n
                if k in ("fresh", "reserve10")
                else result("bytes", "full")
                if k.startswith("combined")
                else 0
            )
            if k in ("fits", "stream"):
                assert int(r["full"]) == (n if k == "fits" else 0)
                assert int(r["missed"]) == int(r["false_alarm"]) == 0
            if k.endswith("add"):
                assert not int(r["full"])
            else:
                assert int(r["added"]) == int(r["false_alarm"]) == 0
        counts += result("stream", "decisions")
        assert result("combined", "full") == result("combined_add", "added")
        assert result("combined", "full") <= min(
            result("bytes", "full"), result("reserve10", "full")
        )
        assert (
            result("quarter", "full")
            <= result("half", "full")
            <= result("bytes", "full")
            == result("bytes_add", "added")
        )
    print("decision paths", counts, "cases per method")
    if accuracy_only:
        return
    costs = index(rows(root, "times"), *keys)
    assert set(costs) == set(paths)
    for (p, i, k), r in costs.items():
        for f in ("budget", "decisions", "histories"):
            assert paths[p, i, k][f] == r[f]
        assert bool(r["seed_ns"]) == bool(r["seed_nj"]) == (k == "stream")
        assert int(r["rotations"]) == 11 and 0 <= int(r["quiet"]) <= 11
        assert bool(r["quiet_vs_stream"]) == (int(r["quiet"]) >= 3)
        for f in ("ns", "energy_nj", "cpu_ns", "instructions", "cycles"):
            assert float(r[f]) > 0
        for base in ("stream", "bytes", "add", "bytes_add", "fits"):
            for field, prefix in (("ns", "vs_"), ("energy_nj", "energy_vs_")):
                assert math.isclose(
                    float(costs[p, i, base][field]) / float(r[field]),
                    float(r[prefix + base]),
                    rel_tol=1e-5,
                    abs_tol=1e-5,
                )
    guards = rows(root, "guard")
    assert len(guards) == 2
    for r in guards:
        assert int(r["accepted"]) == 55 and int(r["discarded"]) >= 0
        assert int(r["builders_peak"]) == int(r["other_tests_peak"]) == 0
        assert float(r["pre_peak"]) <= 0.15 and float(r["background_peak"]) <= 0.18
        assert float(r["max_gap_s"]) <= 0.60
    print("decision timing", len(costs), "methods and workloads")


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
    fits()
    domains()
    for folder in (RESULTS / "adapt32", RESULTS / "adapt8"):
        checks(folder)
        intervals([folder], folder)
    languages()
    augmented()
    prospect()
    decisions(args.accuracy_only)
    fixed_transfer()
    sparse_transfer()
    headroom()
    feedback()
    tail()
    search()
    families()
    anchor()
    if not args.accuracy_only:
        for folder in (
            *panels,
            RESULTS / "integrated",
            RESULTS / "adapt32",
            RESULTS / "prospect" / "records",
        ):
            timing(folder)
        matched()
        arrival()
        staging("staging", 12)
        staging("scaled", 16)
        placebo()
        request_costs()
    print("portable checks passed")
