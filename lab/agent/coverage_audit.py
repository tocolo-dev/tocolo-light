"""Check follow-up choices and trial counts using only Python and tracked reports."""

import runpy
from itertools import product
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
packet = runpy.run_path(str(HERE / "packet_audit.py"))
common = packet["common"]
index, near, guards = common["index"], common["near"], common["guards"]
errors, profiles = common["errors"], common["PILOT"]
read, digest = packet["read"], packet["digest"]


def trial(base, groups, methods, rotations):
    guards(base + "/guard", {"runs": len(groups) * len(profiles) * rotations})
    rows = index(base + "/times", "group", "profile", "method")
    assert set(rows) == set(product(groups, profiles, methods))
    for (g, p, _), r in rows.items():
        assert int(r["rotations"]) == rotations and 0 <= int(r["quiet"]) <= rotations
        for f in ("first_ns", "first_energy_nj", "pressure_ns", "reuse_ns"):
            assert float(r[f]) > 0
            for ref in ("chosen", "before"):
                k = ref + "_" + f + "_ratio"
                if k in r:
                    near(r[k], float(r[f]) / float(rows[g, p, ref][f]))
    return rows


def misses(r, n=5):
    return int(r["under" + str(n)]) + int(r["over" + str(n)])


def medium():
    plan = read("medium_sweep.json")
    choice = read("medium_choice.json")
    assert choice["panels"] == digest("medium_cases.json")
    assert choice["plan"] == plan["plan"] == digest("MEDIUM.md")
    assert choice["previous"] == plan["earlier"] == digest("recheck_choice.json")
    assert choice["sweep"] == digest("medium_sweep.json")
    assert choice["ranking"] == digest("results/medium/screen/selection.csv")
    assert plan["schedule"] == digest("results/medium/schedules.csv")
    assert plan["summary"] == digest("results/medium/accuracy.csv")
    assert plan["reference"] == digest("medium_reference.rs")
    schedules = index("medium/schedules", "group", "method", "shift")
    accuracy = index("medium/accuracy", "group", "method")
    assert len(schedules) == 592 and len(accuracy) == 74
    limits = {"wape": 0.90, "p99": 0.90, "misses": 0.80, "token_tail": 1.0}
    for r in schedules.values():
        errors(r)
        assert misses(r) == int(r["misses"])
    for (g, k), r in accuracy.items():
        ratios = []
        for name, stat in (("current", lambda v: v[0]), ("median", median)):
            for f in limits:
                a, b = [
                    stat([float(schedules[g, m, str(j)][f]) for j in range(8)])
                    for m in (k, "chosen")
                ]
                near(a, r[name + "_" + f])
                offset = 0.5 if f == "misses" and min(a, b) == 0 else 0.0
                ratios.append((a + offset) / (b + offset))
                near(ratios[-1], r[name + "_" + f + "_ratio"])
        near(geometric_mean(ratios), r["error"])
    budgets = {r["budget"] for r in accuracy.values()} - {"baseline"}
    assert len(budgets) == 8
    assert set(plan["methods"]) == {
        min(
            (float(r["error"]), k)
            for (g, k), r in accuracy.items()
            if g == "coding" and r["budget"] == b
        )[1]
        for b in budgets
    }
    groups = ("coding", "smith")
    rows = trial("medium/screen", groups, ("before", "chosen", *plan["methods"]), 10)
    ranks = index("medium/screen/selection", "method")
    assert set(ranks) == set(product(("chosen", *plan["methods"])))
    for (k,), r in ranks.items():
        t, e = [
            median(
                float(rows[g, p, k]["chosen_first_" + f + "_ratio"])
                for g, p in product(groups, profiles)
            )
            for f in ("ns", "energy_nj")
        ]
        near(t, r["time_ratio"])
        near(e, r["energy_ratio"])
        near((t * float(accuracy["coding", k]["error"])) ** 0.375 * e**0.25, r["score"])
        good = t <= 1.15 and all(
            median(float(rows[g, p, k]["before_first_ns_ratio"]) for p in profiles)
            <= 1.05
            for g in groups
        )
        assert int(r["speed"]) == good
        for stage in ("improved", "qualified"):
            passes = good
            for prefix in ("current_", "median_"):
                passes &= float(accuracy["search", k][prefix + "wape_ratio"]) <= 1.05
                for field, bound in limits.items():
                    value = float(accuracy["coding", k][prefix + field + "_ratio"])
                    if stage == "qualified":
                        passes &= value <= bound
                    elif field != "token_tail":
                        passes &= value < 1
            assert int(r[stage]) == passes
    assert not any(int(r["qualified"]) for r in ranks.values())
    winner = min(
        (float(r["score"]), k) for (k,), r in ranks.items() if int(r["improved"])
    )[1]
    assert choice["status"] == "improved" and choice["winner"] == winner
    assert choice["layout"] == plan["methods"][winner]
    trial(
        "medium/confirm",
        ("tools", "pages", "search"),
        ("before", "regular", "chosen", "new"),
        8,
    )
    data = index("medium/confirm/accuracy", "panel", "subset", "method")
    paired = index("medium/confirm/paired", "panel", "subset", "metric")
    assert len(data) == 20 and len(paired) == 8
    for r in data.values():
        errors(r)
    for (p, subset, metric), r in paired.items():
        a, b = (data[p, subset, k] for k in ("chosen", "new"))
        n = int(r["n"])
        assert n == int(a["n"]) == int(b["n"]) and a["tokens"] == b["tokens"]
        assert misses(a) - misses(b) == int(r["resolved"]) - int(r["introduced"])
        change = (
            (int(b["absolute"]) - int(a["absolute"])) / int(a["tokens"])
            if metric == "wape"
            else (misses(b) - misses(a)) / n
        )
        near(r["difference"], 100 * change)
        assert float(r["low"]) <= float(r["difference"]) <= float(r["high"])
    assert sum(int(data[p, "all", "regular"]["n"]) for p in ("tools", "pages")) == 58368
    print("Checked 592 placements, eight finalists and 58,368 held-out counts")


def shapes():
    choice = read("shape_choice.json")
    tables = read("shape_fits.json")
    packs = tables["packs"]
    assert len(packs) == 14 and all(
        set(v) == common["PROFILES"] for v in packs.values()
    )
    assert packs["all0"] == read("passage_fits.json")["tables"]["t16p10"]
    assert tables["labels"] == digest("shape_labels.json")
    assert read("shape_labels.json")["design"] == digest("shape_inputs.json")
    assert read("shape_inputs.json")["reserved"] == digest("shape_cases.json")
    assert sum(read("shape_inputs.json")["counts"].values()) == 11421
    for key, path in {
        "plan": "SHAPES.md",
        "panels": "shape_cases.json",
        "previous": "medium_choice.json",
        "fits": "shape_fits.json",
        "worker": "shape_worker.rs",
        "script": "shape_select.py",
        "kernel": "medium.rs",
        "accuracy": "results/shapes/accuracy.csv",
        "ranking": "results/shapes/selection.csv",
    }.items():
        assert choice[key] == digest(path)
    dev = index("shapes/accuracy", "panel", "fit")
    sel = index("shapes/selection", "fit")
    sizes = {
        "final": 512,
        "coding": 37,
        "smith": 512,
        "transfer": 512,
        "tools": 1024,
        "pages": 512,
    }
    assert set(dev) == set(product((*sizes, "pool"), packs)) and set(sel) == set(
        product(packs)
    )
    for r in dev.values():
        errors(r)
    for k in packs:
        pooled(dev, sizes, k)

    def fields(k):
        r = dev["pool", k]
        return [float(r[f]) for f in ("wape", "p99", "token_tail")] + [
            max(float(r["under_pct"]), float(r["over_pct"])),
            misses(r, 10) + 0.5,
        ]

    for (k,), r in sel.items():
        values = [a / b for a, b in zip(fields(k), fields("all0"), strict=True)]
        for name, x in zip(
            ("wape", "p99", "token_tail", "max", "outside10"), values, strict=True
        ):
            near(r[name + "_ratio"], x)
        near(r["score"], geometric_mean(values))
        largest = max(
            float(dev[p, k]["wape"]) / float(dev[p, "all0"]["wape"]) for p in sizes
        )
        near(largest, r["worst_panel_wape_ratio"])
        allowed = max(values[:2]) <= 1.02 and largest <= 1.05 and max(values[3:]) < 1
        assert int(r["eligible"]) == allowed and int(r["qualified"]) == (
            allowed and values[2] <= 0.90
        )
    assert not any(int(r["qualified"]) for r in sel.values())
    winner = min(
        (float(r["score"]), k) for (k,), r in sel.items() if int(r["eligible"])
    )[1]
    assert [k for (k,), r in sel.items() if int(r["selected"])] == [winner]
    assert choice["winner"] == winner and choice["status"] == "partial"
    print(
        "Verified 266 tables by manifest and the structural screen on 118,142 development comparisons"
    )


def pooled(rows, sizes, k):
    summary = rows["pool", k]
    for f in (
        "absolute",
        "signed",
        "tokens",
        "n",
        "under5",
        "over5",
        "under10",
        "over10",
        "under512",
        "over512",
    ):
        assert sum(int(rows[p, k][f]) for p in sizes) == int(summary[f])
    for f in ("worst_under", "worst_over", "under_pct", "over_pct"):
        near(max(float(rows[p, k][f]) for p in sizes), summary[f])
    for p, n in sizes.items():
        assert int(rows[p, k]["n"]) == n * 38


def calibration():
    keys = ("all0", read("shape_choice.json")["winner"])
    sizes = {"code": 512, "search": 160, "multibyte": 256}
    confirmation = index("shapes/confirm/accuracy", "panel", "method")
    pairs = index("shapes/confirm/paired", "panel", "metric")
    methods = ("regular", "sampled", "before", "chosen", *keys)
    assert set(confirmation) == set(product((*sizes, "pool"), methods))
    assert set(pairs) == set(
        product((*sizes, "pool"), ("wape", "outside5", "outside10", "under512"))
    )
    for k in methods:
        pooled(confirmation, sizes, k)
    for (p, k), r in confirmation.items():
        errors(r)
        assert (r["absolute"] == "0") == (k == "regular")
        assert r["tokens"] == confirmation[p, "regular"]["tokens"]
        for n in (5, 10):
            issues = int(r["issues_over" + str(n)])
            assert issues <= misses(r, n) <= 38 * issues
    for (p, f), r in pairs.items():
        a, b = [confirmation[p, k] for k in keys]
        assert int(a["n"]) == int(r["n"]) == int(r["issues"]) * 38
        if f == "wape":
            change = (int(b["absolute"]) - int(a["absolute"])) / int(a["tokens"])
        else:
            if f == "under512":
                count = int(b[f]) - int(a[f])
            else:
                n = int(f.removeprefix("outside"))
                count = misses(b, n) - misses(a, n)
            assert count == int(r["worsened"]) - int(r["improved"])
            change = count / int(a["n"])
        for prefix, limit in (("issues_", "issues"), ("", "n")):
            assert (
                0
                <= int(r[prefix + "improved"]) + int(r[prefix + "worsened"])
                <= int(r[limit])
            )
        near(r["difference"], 100 * change)
        assert float(r["low"]) <= float(r["difference"]) <= float(r["high"])
    times = trial("shapes/confirm", sizes, (*keys, "regular", "sampled"), 8)
    for (p, i, k), r in times.items():
        for f in ("first_ns", "first_energy_nj", "pressure_ns", "reuse_ns"):
            near(
                r["base_" + f + "_ratio"], float(r[f]) / float(times[p, i, keys[0]][f])
            )
        assert 0 <= int(r["outside5"]) <= 32 and float(r["wape"]) >= 0
    new = [r for (g, i, k), r in times.items() if k == keys[1]]
    t = median(float(r["base_first_ns_ratio"]) for r in new)
    print(
        f"Structural check on {sum(sizes.values()) * 38:,} comparisons, new tables cost {t:.3f} times prior"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    medium()
    shapes()
    calibration()
