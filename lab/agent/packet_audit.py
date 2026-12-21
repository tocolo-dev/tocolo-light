"""Recompute first-pass accuracy and cost checks from the tracked aggregates."""

import argparse
import hashlib
import json
import runpy
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
common = runpy.run_path(str(HERE / "recheck_audit.py"))
index = common["index"]
near = common["near"]
errors = common["errors"]
guards = common["guards"]
PILOT = common["PILOT"]
PROFILES = common["PROFILES"]
METHODS = (
    "before",
    "after",
    "calibrated",
    "same",
    "p14s",
    "p14x",
    "p14q",
    "p14m",
    "p14y",
    "p16",
    "p16x",
    "p16q",
    "p16y",
    "p30x",
)
CONTROLS = ("regular", "sampled", "bytes4", "chars4")


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def fits():
    previous = None
    for key, n in (("web", 8), ("structure", 6), ("passage", 12), ("variance", 6)):
        tables = read(key + "_fits.json")
        if key == "variance":
            assert tables["choice"] == digest("variance_base.json")
            base = read("variance_base.json")
            assert base["plan"] == digest("VARIANCE.md") and base["training"] == digest(
                "passage_fits.json"
            )
            assert base["screen"] == digest("results/passages/accuracy.csv")
            assert tables["tables"]["var0"] == previous[base["base"]]
        else:
            label = read(key + "_labels.json")
            inputs_path = (
                "web_fit_inputs.json" if key == "web" else key + "_inputs.json"
            )
            inputs = read(inputs_path)
            assert tables["training"] == digest(key + "_labels.json")
            assert label["inputs"] == digest(inputs_path)
            assert set(label["counts"]) == PROFILES and inputs["counts"] > 0
            if key == "structure":
                assert tables["tables"]["tiles0"] == previous["web444"]
            if key == "passage":
                for w in (16, 256):
                    assert tables["tables"][f"t{w}p00"] == previous[f"tiles{w}"]
        previous = tables["tables"]
        assert len(previous) == n
        for t in previous.values():
            assert set(t) == PROFILES and all(len(h) == 64 for h in t.values())


def same(a, b):
    skip = {"method", "layout", "fit"}
    assert all(a[k] == b[k] for k in (a.keys() & b.keys()) - skip)


def training():
    fits()
    dev = index("packet/development", "group", "layout")
    seen = {}
    for folder, prefix in (
        ("structure", "structure"),
        ("passages", "passage"),
        ("variance", "variance"),
    ):
        t = index(folder + "/accuracy", "group", "fit", "layout")
        fits_in_file = read(prefix + "_fits.json")["tables"]
        layouts = {"scan"} | {k for g, k in dev if k not in ("before", "after")}
        assert len(layouts) == 17
        assert set(t) == set(
            product(("coding", "short", "search", "validation"), fits_in_file, layouts)
        )
        for (g, k, l), row in t.items():
            errors(row)
            if (
                folder == "structure"
                and k == "tiles0"
                and g != "validation"
                and l != "scan"
            ):
                same(row, dev[g, l])
            if folder == "passages" and k.endswith("p00"):
                same(row, seen[g, "tiles" + k[1:-3], l])
            if folder == "variance":
                if k == "var0":
                    same(row, seen[g, read("variance_base.json")["base"], l])
                if l == "scan":
                    assert float(row["diff_vs_scan"]) == int(row["max_vs_scan"]) == 0
            for a, b in (("same", "calibrated"), ("p14x", "p14q"), ("p16x", "p16q")):
                if l == a:
                    same(row, t[g, k, b])
        seen.update(t)
    ret = index("retention/controls", "panel", "metric", "fit")
    assert len(ret) == 23 * 14
    for (p, m, k), r in ret.items():
        errors(r)
        if k == "var0":
            same(r, ret[p, m, read("variance_base.json")["base"]])
        if m == "net":
            for name in ("signed", "absolute", "worst_under", "worst_over"):
                assert r[name] == ret[p, "final", k][name]
    print(len(seen), "fit and layout rows and", len(ret), "other controls verified")


def check_counts(stage, panels):
    base = "packet/" + stage + "/"
    table = index(base + "accuracy", "panel", "method")
    profiles = index(base + "profiles", "panel", "method", "format", "profile")
    assert len(profiles) == len(table) * len(PROFILES) * 2
    assert {p for p, k in table} == set(panels)
    for (panel, k), r in table.items():
        errors(r)
        assert int(r["n"]) == panels[panel] * 38
        parts = [
            profiles[panel, k, f, i] for f in ("records", "plain") for i in PROFILES
        ]
        for a in parts:
            errors(a)
            assert int(a["n"]) == panels[panel]
        for col in (
            "n",
            "tokens",
            "absolute",
            "signed",
            "under5",
            "over5",
            "under10",
            "over10",
            "under512",
            "over512",
        ):
            assert int(r[col]) == sum(int(a[col]) for a in parts)
        for col in ("worst_under", "worst_over"):
            assert int(r[col]) == max(int(a[col]) for a in parts)
        if k == "regular":
            assert int(r["absolute"]) == 0
        if k == "before":
            same(r, table[panel, "after"])
    if stage == "validation":
        assert {k for _, k in table} == {*CONTROLS, *METHODS}
        prev = index("structure/accuracy", "group", "fit", "layout")
        for k in METHODS[2:]:
            same(table["validation", k], prev["validation", "tiles0", k])
    print(len(table), "pooled and", len(profiles), stage, "profile results verified")
    return table


def timing():
    guards("packet/guard", {"runs": 168})
    trials = index("packet/times", "group", "profile", "method")
    assert set(trials) == set(product(("coding", "search", "literal"), PILOT, METHODS))
    for (g, i, k), r in trials.items():
        assert int(r["rotations"]) == 14
        for m in ("before", "after", "calibrated"):
            for c in ("ns", "energy_nj"):
                near(
                    r[f"{m}_{c}_ratio"],
                    float(r["first_" + c]) / float(trials[g, i, m]["first_" + c]),
                )
    groups = index("packet/summary", "panel", "method")
    assert len(groups) == len(METHODS) * 2
    for (p, k), r in groups.items():
        entries = [
            x
            for (g, _, name), x in trials.items()
            if (p == "coding") == (g == "coding") and k == name
        ]
        assert int(r["pairs"]) == len(entries)
        assert int(r["wins"]) == sum(float(x["before_ns_ratio"]) < 1 for x in entries)
        for col in r.keys() & entries[0].keys() - {"method"}:
            near(r[col], median(float(x[col]) for x in entries))
    print(len(trials), "timing cells verified")


def screens():
    entries = index("challenge/accuracy", "group", "method")
    assert len(entries) == 56
    for r in entries.values():
        errors(r)
    for key, n in (("one", 168), ("alternate", 288), ("corrections", 864)):
        data = index(key + "/accuracy", "group", "fit", "layout")
        assert len(data) == n
        for (g, _, _), r in data.items():
            errors(r)
            assert r["tokens"] == entries[g, "before"]["tokens"]
    alt = index("alternate/accuracy", "group", "fit", "layout")
    for (g, k, l), r in data.items():
        if k == "shrink0":
            same(r, alt[g, "t16p10", l])
    w = read("correction_fits.json")["tables"]
    assert w["shrink0"] == read("passage_fits.json")["tables"]["t16p10"]
    schedules = index("positions/schedules", "group", "method", "seed")
    metrics = index("positions/summary", "group", "method", "metric")
    assert len(schedules) == 4 * 11 * 16 and len(metrics) == 4 * 11 * 11
    for (g, k, f), r in metrics.items():
        values = [float(schedules[g, k, str(s * 8192)][f]) for s in range(16)]
        for func in (min, median, max):
            near(r[func.__name__], func(values))
        near(r["current"], values[0])
        if f in entries[g, k]:
            near(r["current"], entries[g, k][f])
    print("Single lookups, alternating corrections and 16 placements verified")


def decision():
    from statistics import geometric_mean

    guards("challenge/guard", {"runs": 168})
    times = index("challenge/times", "group", "profile", "method")
    summary = index("challenge/summary", "panel", "method")
    score = index("challenge/selection", "method")
    accuracy = index("challenge/accuracy", "group", "method")
    positions = index("positions/summary", "group", "method", "metric")
    choice = read("recheck_choice.json")
    assert choice["ranking"] == digest("results/challenge/selection.csv")
    for k, p in (
        ("plan", "TRADEOFF.md"),
        ("split", "recheck_cases.json"),
        ("transfer", "smith_cases.json"),
        ("nonascii", "nonascii_cases.json"),
        ("limits", "LIMITS.md"),
        ("confirmation", "HEAD_TO_HEAD.md"),
    ):
        assert choice[k] == digest(p)
    assert len(score) == 14 and len(times) == 168 and len(summary) == 28
    for (k,), r in score.items():
        for group, panels in (
            ("coding", ["coding"]),
            ("search", ["search", "literal"]),
        ):
            cost = summary[group, k]
            for metric in ("first_ns", "first_energy_nj"):
                rel = [
                    float(times[g, i, k][metric]) / float(times[g, i, "before"][metric])
                    for g in panels
                    for i in PILOT
                ]
                near(cost["before_" + metric + "_ratio"], median(rel))
        for c, m in (("time", "first_ns"), ("energy", "first_energy_nj")):
            ratio = geometric_mean(
                float(summary[g, k]["before_" + m + "_ratio"])
                for g in ("coding", "search")
            )
            near(r[c + "_ratio"], ratio)
        rates = []
        goal = True
        for g in ("coding", "search", "validation"):
            for m in ("wape", "p99", "token_tail"):
                v = float(accuracy[g, k][m]) / float(accuracy[g, "before"][m])
                rates.append(v)
                if g != "coding":
                    goal &= v < 1 if m == "token_tail" else v <= 0.8
                key = "before" if k == "after" else k
                if (g, key, m) in positions:
                    rates.append(
                        float(positions[g, key, m]["median"])
                        / float(positions[g, "before", m]["median"])
                    )
        speed = float(r["coding_ratio"]) <= 1.05 and float(r["search_ratio"]) <= 0.85
        assert int(r["qualified"]) == int(goal and speed)
        if r["score"]:
            assert len(rates) == 18
            near(r["error_ratio"], geometric_mean(rates))
            plain = (float(r["time_ratio"]) * geometric_mean(rates)) ** 0.5
            near(r["without_energy"], plain)
            near(r["score"], plain**0.75 * float(r["energy_ratio"]) ** 0.25)
    ranked = [v for v in score.values() if v["score"]]
    qualified = [v for v in ranked if int(v["qualified"])]
    improved = [v for v in ranked if int(v["speed"]) and int(v["improved"])]
    pool = qualified or improved or ranked
    for metric, name in (("score", "method"), ("without_energy", "without_energy")):
        winner = min(pool, key=lambda v: (float(v[metric]), v["method"]))
        assert winner["method"] == choice[name]
    print("Tradeoff verified", choice["method"], choice["status"])


def locked(data):
    intervals = index(
        "packet/final/intervals", "panel", "method", "reference", "metric"
    )
    assert len(intervals) == 4 * 5 * 5

    def value(r, k):
        if k == "wape":
            return float(r[k])
        if k.startswith("outside"):
            n = k.removeprefix("outside").split("_")[0]
            return 100 * (int(r["under" + n]) + int(r["over" + n])) / int(r["n"])
        return 100 * int(r[k.split("_")[0]]) / int(r["n"])

    for (g, k, ref, metric), r in intervals.items():
        assert int(r["resamples"]) == 10000 and int(r["units"]) * 38 == int(
            data[g, k]["n"]
        )
        delta = value(data[g, k], metric) - value(data[g, ref], metric)
        assert abs(float(r["difference"]) - delta) < 0.000002
        assert float(r["low"]) <= float(r["high"])
    risks = index("limits/risks", "panel", "method")
    scenarios = index("limits/budgets", "panel", "method", "budget", "subset")
    assert len(risks) == 20 and len(scenarios) == 280
    for k, r in risks.items():
        for f, g in (
            ("max_under", "worst_under"),
            ("max_over", "worst_over"),
            ("below512", "under512"),
            ("above512", "over512"),
        ):
            assert r[f] == data[k][g]
        assert 0 <= int(r["any10"]) <= int(r["any5"]) <= int(r["issues"])
    for (p, k, b, subset), r in scenarios.items():
        n = int(r["n"])
        if subset == "all":
            assert n == int(data[p, k]["n"])
        else:
            assert n <= int(scenarios[p, k, b, "all"]["n"])
        assert 0 <= int(r["verified"]) <= n
        assert (
            0
            <= int(r["remaining_false_accepts"])
            <= int(r["false_accepts"])
            <= int(r["over_budget"])
        )
        assert (
            0
            <= int(r["remaining_false_rejections"])
            <= int(r["false_rejections"])
            <= n - int(r["over_budget"])
        )
    growth = index("growth/errors", "panel", "method", "metric")
    assert len(growth) == 24
    for (p, k, m), r in growth.items():
        assert int(r["n"]) == 128 * (8 if m == "addition" else 1)
        near(r["wape"], 100 * int(r["absolute"]) / int(r["reference_magnitude"]))
        assert r["signed"] == growth[p, k, "end"]["signed"]
        if m == "net":
            assert r["absolute"] == growth[p, k, "end"]["absolute"]
    print("Paired intervals, context decisions and append errors verified")


def costs():
    guards("head_cost/guard", {"runs": 128})
    rows = index("head_cost/summary", "panel", "profile")
    times = index("head_cost/times", "group", "profile", "method")
    truth = index("head_cost/accuracy", "panel", "profile", "method")
    assert len(rows) == 16 and len(times) == 128 and times.keys() == truth.keys()
    for k, v in truth.items():
        errors(v)
        assert int(v["n"]) == 32 and int(times[k]["rotations"]) == 8
        if k[2] in ("hf", "regular"):
            assert int(v["absolute"]) == 0
    for (p, i), r in rows.items():
        use = times[p, i, "chosen"]
        near(r["wape"], truth[p, i, "chosen"]["wape"])
        near(r["first_ns"], use["first_ns"])
        near(r["estimated_nj"], use["first_energy_nj"])
        for method in ("before", "after", "regular", "sampled", "hf", "chars4"):
            other = times[p, i, method]
            near(
                r[method + "_speedup"],
                float(other["first_ns"]) / float(use["first_ns"]),
            )
            near(
                r[method + "_energy_ratio"],
                float(other["first_energy_nj"]) / float(use["first_energy_nj"]),
            )
        assert int(r["target"]) == int(
            float(r["regular_speedup"]) >= 10 and float(r["wape"]) <= 5
        )
    print("Fresh 8-method costs verified")


def individual():
    guard = index("individual/guard", "stage")
    assert len(guard) == 2
    assert {k.split("/")[-2] for (k,) in guard} == {"idle", "pressure"}
    for row in guard.values():
        assert int(row["accepted"]) == 96
        assert int(row["builders_peak"]) == int(row["other_tests_peak"]) == 0
        assert float(row["pre_peak"]) <= 0.15 and float(row["background_peak"]) <= 0.18
        assert float(row["max_gap_s"]) <= 0.6
    populations = index("packet/final/accuracy", "panel", "method")
    risks = index("limits/risks", "panel", "method")
    changes = index("individual/transitions", "panel", "event", "unit")
    tails = index("individual/tails", "panel", "selected_by")
    assert len(changes) == 32 and len(tails) == 12
    for (p, event, unit), r in changes.items():

        def expected(k, p=p, event=event, unit=unit):
            if unit == "issue":
                field = {
                    "outside5": "any5",
                    "outside10": "any10",
                    "under5": "any_under5",
                    "under512": "any_under512",
                }[event]
                return int(risks[p, k][field])
            assert unit == "comparison"
            item = populations[p, k]
            if event.startswith("outside"):
                n = event.removeprefix("outside")
                return int(item["under" + n]) + int(item["over" + n])
            return int(item[event])

        n, res, persist, new, other = [
            int(r[f]) for f in ("n", "resolved", "persistent", "introduced", "neither")
        ]
        assert min(res, persist, new, other) >= 0 and n == res + persist + new + other
        assert n == int(
            risks[p, "chosen"]["issues"]
            if unit == "issue"
            else populations[p, "chosen"]["n"]
        )
        assert (
            expected("before") == res + persist and expected("chosen") == persist + new
        )
    for (p, k), r in tails.items():
        n = int(r["n"])
        assert n == sum(int(r[f]) for f in ("better", "tied", "worse"))
        for m in ("before", "chosen"):
            total = int(r[m + "_absolute"])
            near(r[m + "_mean"], total / n)
            if k == "all":
                assert total == int(populations[p, m]["absolute"]) and n == int(
                    populations[p, m]["n"]
                )
            elif m == k:
                assert n * 100 >= int(populations[p, m]["n"])
                assert float(r[k + "_median"]) >= int(r["threshold"])
    timed = index("head_cost/accuracy", "panel", "profile", "method")
    calls = index("individual/times", "panel", "profile", "mib", "method")
    assert len(calls) == 192
    for (p, i, mib, k), r in calls.items():
        a = timed[p, i, k]
        assert (
            mib in ("0", "32")
            and int(r["n"]) == int(a["n"]) == 32
            and int(r["rounds"]) == 6
        )
        assert 0 < float(r["p50_ns"]) <= float(r["p95_ns"])
        n = int(r["within5"])
        assert n == 32 - int(a["under5"]) - int(a["over5"])
        assert (
            max(n + int(r["tenfold"]) - 32, 0)
            <= int(r["both"])
            <= min(n, int(r["tenfold"]))
        )
        assert 0 <= int(r["faster_equal_or_better"]) <= int(r["faster_before"]) <= 32
        if k in ("regular", "sampled", "before", "after"):
            near(r["speed_" + k], 1)
    print("Individual errors, paired tails and request-level speeds verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    a = parser.parse_args()
    training()
    screens()
    check_counts("validation", {"validation": 256})
    if not a.development_only:
        timing()
        decision()
        final = check_counts(
            "final", {"final": 512, "coding": 37, "smith": 512, "transfer": 512}
        )
        locked(final)
        costs()
        individual()
