"""Cross-check the committed aggregates. Requires only standard-library Python.

Run without local datasets or weights. The private observer trace is rechecked
by guard_report.py on the measurement host. This file checks internal consistency.
"""

import csv
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TIMED = (0, 5, 8, 11)
METHODS = ("regular", "sampled", "compact", "segmented", "sel", "bytes4", "chars4")
FOLLOWUP = ("regular", "compact", "shared", "pair", "quartet")
PLAIN = ("plain32", "plain48", "plain80", "plain96", "plain128")
STANDALONE = ("regular", "compact", "segmented", *PLAIN, "bytes4")
BALANCE = (
    "regular",
    "compact",
    "sampled",
    "pair128",
    "segmented",
    "recentered",
    "bytes4",
    "half",
    "chars4",
)
LARGE = ("chunks", "passages", "code", "dialogues")
FILTERS = ("regular", "bytes4", "segmented", "compact", "plain48", "plain128")
CAPS = {
    "questions": (32,),
    "requests": (128,),
    "chunks": (256, 512),
    "passages": (256, 512),
    "code": (2048, 4096),
    "dialogues": (2048,),
}


def read(name):
    with (RESULTS / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def indexed(name, *fields):
    rows = read(name)
    data = {tuple(r[k] for k in fields): r for r in rows}
    assert len(data) == len(rows)
    return data


def verify_error(row, n):
    count = int(row["tokens"])
    absolute = int(row["absolute"])
    signed = int(row["signed"])
    assert 0 <= abs(signed) <= absolute and (absolute - signed) % 2 == 0
    for key, exact in (
        ("wape", 100 * absolute / count),
        ("bias", 100 * signed / count),
        ("mae_tokens", absolute / n),
    ):
        assert abs(exact - float(row[key])) <= 0.0000051
    assert int(row["max_tokens"]) == max(int(row["over"]), int(row["under"]))
    assert 0 <= int(row["outside10"]) <= int(row["outside5"]) <= n
    assert 0 <= float(row["exact_pct"]) <= float(row["within_one_pct"]) <= 100
    if row["method"] == "regular":
        assert absolute == 0
    return int(20 * absolute <= count)


def errors(groups, prefix="", methods=METHODS):
    hashes = json.loads((HERE / "compact_packs.json").read_bytes())
    assert len(hashes) == len(set(hashes.values())) == 19
    assert all(len(bytes.fromhex(h)) == 32 for h in hashes.values())
    intervals = json.loads((RESULTS / (prefix + "intervals.json")).read_bytes())
    totals = indexed(prefix + "accuracy", "group", "method")
    profiles = indexed(prefix + "profiles", "group", "method", "profile")
    split_methods = {
        "": ("compact", "segmented", "sel"),
        "followup_": (),
        "standalone_": STANDALONE[1:],
        "balance_": BALANCE[1:],
    }[prefix]
    sources = (
        indexed(prefix + "sources", "group", "method", "source")
        if split_methods
        else {}
    )
    assert len(sources) == sum(len(x["sources"]) for x in groups.values()) * len(
        split_methods
    )
    assert len(profiles) == len(totals) * len(hashes)
    assert len(totals) == len(groups) * len(methods)
    ids = {r["profile"]: r["family"] for r in profiles.values()}
    assert set(ids.values()) == set(hashes)
    assert sorted(map(int, ids)) == [
        0,
        1,
        5,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        18,
        19,
        20,
        21,
        22,
        25,
    ]
    if not prefix:
        assert intervals["commands"]["clusters"] == 192
    elif prefix == "balance_":
        packs = json.loads((HERE / "center_packs.json").read_bytes())
        assert set(packs) == {family + ".tlp" for family in hashes}
        assert len(set(packs.values())) == 19
        assert all(len(bytes.fromhex(h)) == 32 for h in packs.values())
        assert intervals["commands"]["clusters"] == 64
    else:
        if prefix == "followup_":
            file, keys, ext = "long_packs.json", ("pair", "quartet"), "bin"
        else:
            file, keys, ext = "plain_packs.json", PLAIN, "tlp"
        packs = json.loads((HERE / file).read_bytes())
        assert set(packs) == {f"{family}-{k}.{ext}" for family in hashes for k in keys}
        assert len(set(packs.values())) == len(packs)
        assert all(len(bytes.fromhex(h)) == 32 for h in packs.values())
    for g, panel in groups.items():
        n = panel["n"]
        assert sum(panel["sources"].values()) == n
        assert intervals[g]["draws"] == 4000
        if prefix and g != "commands":
            assert intervals[g]["clusters"] == n
        for k in methods:
            row = totals[g, k]
            family = [profiles[g, k, i] for i in ids]
            assert all(
                int(r["n"]) == n and ids[r["profile"]] == r["family"] for r in family
            )
            assert int(row["n"]) == n and int(row["profiles"]) == len(hashes)
            assert int(row["under5_cells"]) == sum(verify_error(r, n) for r in family)
            verify_error(row, n * len(family))
            assert all(
                r["tokens"] == profiles[g, "regular", r["profile"]]["tokens"]
                for r in family
            )
            if k == "sampled":
                assert all(0 <= int(r["exact_fallback"]) <= n for r in family)
            if prefix:
                assert max(float(r["wape"]) for r in family) == float(row["worst"])
                if k == "shared":
                    for r in family:
                        assert r == dict(profiles[g, "compact", r["profile"]], method=k)
            split = k in split_methods
            if split:
                parts = [sources[g, k, label] for label in panel["sources"]]
                for part in parts:
                    size = panel["sources"][part["source"]]
                    assert int(part["n"]) == size
                    verify_error(part, size * len(hashes))
            for field in (
                "tokens",
                "signed",
                "absolute",
                "outside5",
                "outside10",
                "n20",
            ):
                assert int(row[field]) == sum(int(r[field]) for r in family)
                if split:
                    assert int(row[field]) == sum(int(r[field]) for r in parts)
    if prefix:
        return profiles
    for r in read("coverage"):
        if r["subset"] == "all" and not r["method"].startswith("full_"):
            target = totals[r["group"], r["method"]]
            assert all(
                r[f] == target[f] for f in ("tokens", "absolute", "max_tokens", "wape")
            )
    for r in read("extremes"):
        g = r["group"]
        assert r["source"] in groups[g]["sources"]
        assert abs(int(r["compact"]) - int(r["truth"])) == int(
            totals[g, "compact"][r["direction"]]
        )
        if r["payload"] == r["total_bytes"]:
            assert all(r[k] == r["full_" + k] for k in ("compact", "segmented"))
    return profiles


def check_time(m, full, rotations):
    assert int(m["rotations"]) == rotations
    assert 0 <= int(m["paired_wins"]) <= rotations
    assert float(m["paired_min"]) <= float(m["paired_median"]) <= float(m["paired_max"])
    assert (
        0 < float(m["first_min_ns"]) <= float(m["first_ns"]) <= float(m["first_max_ns"])
    )
    for phase in ("first", "pressure", "reuse"):
        for field in ("ns", "energy_nj"):
            key = phase + "_" + field
            if float(m[key]) > 0:
                ratio = float(full[key]) / float(m[key])
                assert math.isclose(
                    ratio, float(m[key + "_ratio"]), rel_tol=0.000002, abs_tol=0.000002
                )


def matched(groups, profiles, filename, methods, rotations):
    data = indexed(filename, "group", "method", "profile")
    assert len(data) == len(groups) * len(TIMED) * len(methods)
    for g, panel in groups.items():
        for i in map(str, TIMED):
            full = data[g, "regular", i]
            for k in methods:
                m = data[g, k, i]
                a = profiles[g, k, i]
                assert int(m["n"]) == panel["n"]
                assert a["wape"] == m["wape"]
                passed = int(a["tokens"]) >= 20 * int(a["absolute"])
                if "both" in m:
                    assert int(m["both"]) == int(
                        passed and float(m["first_ns_ratio"]) >= 10
                    )
                check_time(m, full, rotations)
    return data


def latency(groups, profiles):
    data = matched(groups, profiles, "timings", METHODS, 7)
    pairs = indexed("paired", "group", "profile")
    assert len(pairs) == len(groups) * len(TIMED)
    for g in groups:
        for i in map(str, TIMED):
            full = data[g, "regular", i]
            c = data[g, "compact", i]
            pair = pairs[g, i]
            assert pair["both"] == c["both"] and pair["wape"] == c["wape"]
            assert (
                pair["compact_ns"] == c["first_ns"]
                and pair["exact_ns"] == full["first_ns"]
            )
            assert pair["segmented_ns"] == data[g, "segmented", i]["first_ns"]
            assert pair["exact_speedup"] == c["first_ns_ratio"]
            for field, delta in (
                ("first_ns", "saved_ns"),
                ("first_energy_nj", "saved_nj"),
            ):
                assert (
                    abs(float(pair[delta]) - float(full[field]) + float(c[field]))
                    < 0.000052
                )
    for r in read("launch"):
        assert int(r["starts"]) == 20 and float(r["total_ns"]) <= float(
            r["p90_total_ns"]
        )
    for r in read("bursts"):
        assert int(r["batches"]) * int(r["width"]) == 192
        assert 0 <= float(r["p50_ns"]) <= float(r["p95_ns"])
    assert len(indexed("launch", "group", "profile", "method")) == 60
    assert len(indexed("bursts", "group", "profile", "method", "width", "mib")) == 288
    return pairs


def isolated_calls(file, data, n, rotations):
    isolated = indexed(file, "group", "method", "profile", "mib")
    assert len(isolated) == len(data) * 3
    for key in data:
        for size in ("0", "8", "32"):
            r = isolated[(*key, size)]
            assert int(r["n"]) == n and int(r["rotations"]) == rotations
            assert float(r["mean_ns"]) > 0
            assert 0 <= float(r["median_ns"]) <= float(r["p95_ns"])
    return isolated


def followup():
    panels = json.loads((HERE / "transfer.json").read_bytes())["inputs"]
    assert sum(x["n"] for x in panels.values()) == 3131
    profiles = errors(panels, "followup_", FOLLOWUP)
    data = matched(panels, profiles, "followup_first", FOLLOWUP, 10)
    isolated_calls("followup_isolated", data, 128, 5)
    for method in FOLLOWUP[2:]:
        tests = [r for r in profiles.values() if r["method"] == method]
        passed = sum(int(r["tokens"]) >= 20 * int(r["absolute"]) for r in tests)

        def ratios(field, chat=False, k=method):
            values = [
                float(data[g, k, i][field]) / float(data[g, "compact", i][field])
                for g in panels
                for i in map(str, TIMED)
                if (g == "chat") == chat
            ]
            assert len(values) == (4 if chat else 12)
            return median(values)

        first = ratios("first_ns")
        chat = ratios("first_ns", True)
        if method == "shared":
            meets = first <= 0.95 and chat <= 1.03
        else:
            meets = first <= 0.80 and passed == len(tests)
        print(
            f"{method} passed error on {passed}/{len(tests)}. Median time relative to "
            f"Compact {first:.4f}, chat {chat:.4f}, pressure {ratios('pressure_ns'):.4f}, "
            f"reuse {ratios('reuse_ns'):.4f}. Meets numeric criteria = {meets}."
        )
    return len(profiles)


def screening(panels, profiles):
    cases = indexed("filter", "group", "cap", "profile", "method")
    times = indexed("filter_timing", "check", "group", "cap", "profile", "method")
    ids = {x["profile"]: x["family"] for x in profiles.values()}
    assert len(cases) == 9 * len(ids) * len(FILTERS)
    assert len(times) == 2 * 9 * len(TIMED) * len(FILTERS)
    for g, caps in CAPS.items():
        n = panels[g]["n"]
        for i, family in ids.items():
            for k in FILTERS:
                last_fit, last_skip = 0, n
                for cap in caps:
                    b = str(cap)
                    row = cases[g, b, i, k]
                    assert int(row["n"]) == n and row["family"] == family
                    assert row["fits"] == cases[g, b, i, "regular"]["fits"]
                    fits, skip, lost = (
                        int(row[x]) for x in ("fits", "skipped", "lost_fits")
                    )
                    assert last_fit <= fits <= n and 0 <= skip <= last_skip
                    last_fit, last_skip = fits, skip
                    assert 0 <= lost <= min(fits, skip) and skip - lost <= n - fits
                    assert row["wrongly_admitted"] == "0"
                    assert 0 <= int(row["max_spare_lost"]) < cap
                    if k == "regular":
                        assert skip == lost == 0
                    if int(i) in TIMED:
                        for task in ("count", "fits"):
                            full = times[task, g, b, i, "regular"]
                            check_time(times[task, g, b, i, k], full, len(FILTERS))


def ordered(panels):
    timings = indexed("ordered_timing", "group", "profile", "width", "method")
    paths = ("segmented", "compact", "plain48", "plain128")
    methods = ("regular", "loop", *paths, *(k + "_par" for k in paths))
    assert len(timings) == len(panels) * len(TIMED) * 2 * len(methods)
    for g in panels:
        for i in map(str, TIMED):
            for width in ("0", "16"):
                full = timings[g, i, width, "regular"]
                for k in methods:
                    check_time(timings[g, i, width, k], full, len(methods))


def addresses(panels, profiles):
    lines = indexed("lines", "group", "method")
    sizes = {"segmented": 32768, "compact": 1088, **{k: int(k[5:]) for k in PLAIN}}
    assert len(lines) == len(LARGE) * len(sizes)
    for g in LARGE:
        for method, kib in sizes.items():
            row = lines[g, method]
            assert int(row["texts"]) == panels[g]["n"]
            assert (
                0
                < float(row["median_lines"])
                <= int(row["p95_lines"])
                <= int(row["all_lines"])
            )
            assert int(row["all_lines"]) <= int(row["loads"])
            for unit, capacity in (("lines", kib * 8), ("pages", kib // 16)):
                assert (
                    0
                    < int(row["first16_" + unit])
                    <= int(row["all_" + unit])
                    <= capacity
                )

    lower = indexed("profile_bound", "group", "profiles")
    assert len(lower) == 2 * len(panels)
    for g in panels:
        by_family = {
            r["family"]: (int(r["profile"]), int(r["tokens"]))
            for r in profiles.values()
            if r["method"] == "regular" and r["group"] == g
        }
        for size in ("4", "19"):
            row = lower[g, size]
            (a, x), (b, y) = (by_family[row[k]] for k in ("left", "right"))
            assert a != b and (size != "4" or {a, b} <= set(TIMED))
            assert x == int(row["left_tokens"]) and y == int(row["right_tokens"])
            diff = int(row["absolute"])
            assert abs(x - y) <= diff <= x + y and (diff + x - y) % 2 == 0
            assert (
                abs(100 * diff / (x + y) - float(row["min_worst_wape"])) <= 0.00000051
            )
        assert float(lower[g, "4"]["min_worst_wape"]) <= float(
            lower[g, "19"]["min_worst_wape"]
        )


def standalone():
    panels = json.loads((HERE / "stand_inputs.json").read_bytes())["inputs"]
    assert set(panels) == set(CAPS)
    assert sum(x["n"] for x in panels.values()) == 3026
    profiles = errors(panels, "standalone_", STANDALONE)
    addresses(panels, profiles)
    totals = indexed("standalone_accuracy", "group", "method")
    tails = indexed("standalone_extremes", "group", "method", "direction")
    assert len(tails) == len(panels) * (len(STANDALONE) - 1) * 2
    for (g, k, side), r in tails.items():
        assert r["source"] in panels[g]["sources"]
        assert (int(r["size"]) > 512) == (g in LARGE)
        delta = int(r["estimate"]) - int(r["truth"])
        assert (delta if side == "over" else -delta) == int(totals[g, k][side])
        assert profiles[g, k, r["profile"]][side] == totals[g, k][side]
    data = matched(panels, profiles, "standalone_first", STANDALONE, 9)
    isolated = isolated_calls("standalone_isolated", data, 96, 9)
    starts = indexed("standlaunch", "group", "profile", "method")
    packs = ("compact", *PLAIN)
    methods = ("regular", "bytes4", *packs, *("embedded_" + k for k in packs))
    assert len(starts) == 3 * len(TIMED) * len(methods)
    for g in ("questions", "passages", "dialogues"):
        for i in map(str, TIMED):
            for k in methods:
                r = starts[g, i, k]
                assert int(r["starts"]) == 28
                assert (
                    0
                    <= float(r["setup_ns"])
                    <= float(r["total_ns"])
                    <= float(r["p90_total_ns"])
                )
    linked = indexed("linked", "variant")
    before = linked["plain-demo",]
    after = linked["plain-cli",]
    assert int(before["rates"]) == 26 * 29072 * 2
    assert int(after["stand_rates"]) == 26 * 256 * 2
    assert before["stand_rates"] == after["rates"] == "0"
    assert int(after["executable"]) < int(before["executable"])
    for k in PLAIN:
        accuracy = [
            r for r in profiles.values() if r["group"] in LARGE and r["method"] == k
        ]
        speed = [(g, str(i)) for g in LARGE for i in TIMED]
        passed = sum(int(r["tokens"]) >= 20 * int(r["absolute"]) for r in accuracy)
        wins = sum(float(data[g, k, i]["first_ns_ratio"]) >= 10 for g, i in speed)
        cold = sum(
            float(isolated[g, "regular", i, "32"]["mean_ns"])
            >= 10 * float(isolated[g, k, i, "32"]["mean_ns"])
            for g, i in speed
        )
        print(
            f"{k} over 512 bytes meets the error target on {passed}/{len(accuracy)}, "
            f"10x first-pass speed on {wins}/{len(speed)} and 10x after 32 MiB per "
            f"call on {cold}/{len(speed)}. Meets primary criteria = {passed == 76 and wins == 16}."
        )
    screening(panels, profiles)
    ordered(panels)
    development = indexed("plain_development", "stage", "method")
    assert len(development) == 23 + len(PLAIN)
    for (stage, key), row in development.items():
        count = 4 if stage in ("plain", "smaller") else 19
        assert int(row["profiles"]) == count and int(row["cells"]) == 13 * count
        assert sum(1 << int(part[1:]) for part in key.split("+")) == 1024 * int(
            row["kib"]
        )
        assert (int(row["within5"]) == 13 * count) == (float(row["worst_wape"]) <= 5)
    return len(profiles)


def balance():
    panels = json.loads((HERE / "balance_inputs.json").read_bytes())["inputs"]
    assert sum(x["n"] for x in panels.values()) == 3681
    profiles = errors(panels, "balance_", BALANCE)
    timings = matched(panels, profiles, "balance_first", BALANCE, 9)
    primary = ("forum", "articles", "rust", "dialogues")
    total = indexed("balance_accuracy", "group", "method")
    tails = indexed("balance_extremes", "group", "method", "direction")
    assert len(tails) == 2 * len(panels) * (len(BALANCE) - 1)
    for (g, k, d), r in tails.items():
        assert r["source"] in panels[g]["sources"]
        assert (g in primary) == (int(r["size"]) > 512)
        delta = int(r["estimate"]) - int(r["truth"])
        assert max(0, delta if d == "over" else -delta) == int(total[g, k][d])
        assert profiles[g, k, r["profile"]][d] == total[g, k][d]
    summaries = indexed("balance_summary", "method")
    assert len(summaries) == len(BALANCE)
    for k in BALANCE:
        rows = [
            r for r in profiles.values() if r["method"] == k and r["group"] in primary
        ]
        s = summaries[k,]
        assert len(rows) == int(s["cells"]) == 76
        assert int(s["passed"]) == sum(
            20 * int(r["absolute"]) <= int(r["tokens"]) for r in rows
        )
        wape = [100 * int(r["absolute"]) / int(r["tokens"]) for r in rows]
        bias = [100 * abs(int(r["signed"])) / int(r["tokens"]) for r in rows]
        assert abs(float(s["mean_wape"]) - sum(wape) / len(wape)) <= 0.00000051
        assert abs(float(s["worst_wape"]) - max(wape)) <= 0.00000051
        assert abs(float(s["median_abs_bias"]) - median(bias)) <= 0.00000051
        n = sum(int(r["n20"]) for r in rows)
        under = sum(
            round(float(r["under10_pct_20plus"]) * int(r["n20"]) / 100) for r in rows
        )
        assert int(s["n20"]) == n and int(s["under10"]) == under
        assert abs(float(s["under10_pct"]) - 100 * under / n) <= 0.00000051
        if k in ("half", "pair128", "recentered"):
            speed = [
                float(timings[g, k, str(i)]["first_ns_ratio"])
                for i in TIMED
                for g in primary
            ]
            assert len(speed) == 16
            print(
                f"{k} passes accuracy on {s['passed']}/76, 10x speed on {sum(v >= 10 for v in speed)}/16. Mean WAPE {s['mean_wape']}%, median absolute bias {s['median_abs_bias']}%."
            )
    for g in set(panels) - set(primary):
        for k in ("tokens", "absolute", "signed", "outside5", "outside10"):
            assert total[g, "pair128"][k] == total[g, "half"][k]
    return len(profiles)


def interaction():
    cross = indexed("cross", "draw", "group", "method")
    assert len(cross) == 32
    for draw, groups, prefix in (
        ("7", LARGE, "standalone_"),
        ("8", ("forum", "articles", "rust", "dialogues"), "balance_"),
    ):
        totals = indexed(prefix + "accuracy", "group", "method")
        for g in groups:
            base = totals[g, "plain128" if draw == "7" else "pair128"]
            for k in ("pair128", "recentered", "half", "both"):
                r = cross[draw, g, k]
                assert r["texts"] == base["n"] and r["tokens"] == base["tokens"]
                assert 0 <= int(r["over2055"]) <= int(r["texts"])
                assert (
                    0 <= int(r["under10"]) <= int(r["outside5"]) <= 19 * int(r["texts"])
                )
                assert 0 <= int(r["passed"]) <= 19
                assert (
                    abs(100 * int(r["absolute"]) / int(r["tokens"]) - float(r["wape"]))
                    <= 0.00000051
                )
                assert abs(int(r["signed"])) <= int(r["absolute"])
                assert 0 <= float(r["mean_wape"]) <= float(r["worst_wape"])
                assert (int(r["passed"]) == 19) == (float(r["worst_wape"]) <= 5)
                if k == "pair128" or (draw == "8" and k != "both"):
                    ref = base if k == "pair128" else totals[g, k]
                    assert all(
                        r[t] == ref[t] for t in ("absolute", "signed", "outside5")
                    )
                    assert r["passed"] == ref["under5_cells"]
                    assert int(r["under10"]) == round(
                        float(ref["under10_pct_20plus"]) * int(ref["n20"]) / 100
                    )
    boot = json.loads((RESULTS / "balance_uncertainty.json").read_bytes())
    assert boot["draws"] == 4000 and boot["texts"] == 1399
    summaries = indexed("balance_summary", "method")
    assert set(boot["methods"]) == {"pair128", "half", "recentered"}
    for k, stats in boot["methods"].items():
        ref = summaries[k,]
        orig = boot["methods"]["pair128"]["texts_with_large_undercount"]
        count = stats["texts_with_large_undercount"]
        assert count == orig + stats["new_vs_pair128"] - stats["avoided_vs_pair128"]
        assert count <= int(ref["under10"]) <= 19 * count
        for key in ("median_abs_bias", "mean_wape", "under10_pct"):
            m = stats[key]
            assert math.isclose(m["observed"], float(ref[key]), abs_tol=1.1e-6)
            a, b = m["ci95"]
            assert 0 <= a <= b <= 100
            a, b = m["minus_pair128_pp_ci95"]
            assert -100 <= a <= b <= 100
            if k == "pair128":
                assert a == b == 0


def input_loads():
    timing = indexed("reads_timing", "group", "profile", "method")
    methods = ("regular", "pair128", "windows", "direct", "shifted", "three", "joined")
    assert len(timing) == len(CAPS) * len(TIMED) * len(methods)
    for g in CAPS:
        for i in map(str, TIMED):
            ref = timing[g, i, "regular"]
            for k in methods:
                r = timing[g, i, k]
                check_time(r, ref, len(methods))
                for phase in ("first", "pressure", "reuse"):
                    for f in ("instructions", "cycles", "cpu_ns"):
                        assert float(r[phase + "_" + f]) > 0
    for k in methods[2:]:

        def ratios(field, method=k):
            return [
                float(timing[g, str(i), method][field])
                / float(timing[g, str(i), "pair128"][field])
                for g in LARGE
                for i in TIMED
            ]

        relative = ratios("first_ns")
        saved = 1 - median(relative)
        wins = sum(x < 1 for x in relative)
        energy = 1 - median(ratios("first_energy_nj"))
        keep = saved >= 0.05 and wins >= 12 and energy >= 0
        print(
            f"{k} long text time saved {saved:.2%}, {wins}/16 wins, energy saved {energy:.2%}. Replicate = {keep}."
        )


def by_size():
    sizes = json.loads((HERE / "scale_inputs.json").read_bytes())
    assert [int(k[4:]) for k in sizes] == [
        64,
        256,
        1024,
        4096,
        16384,
        65536,
        131072,
        262144,
        524288,
    ]
    assert len(set(sizes.values())) == 9
    assert all(len(bytes.fromhex(h)) == 32 for h in sizes.values())
    panels = {g: {"n": 4 * max(3, min(128, (1 << 19) // int(g[4:])))} for g in sizes}
    natural = json.loads((HERE / "balance_inputs.json").read_bytes())["inputs"]
    panels.update({g: natural[g] for g in ("forum", "articles", "rust", "dialogues")})
    profiles = indexed("scale_profiles", "group", "method", "profile")
    existing = indexed("balance_profiles", "group", "method", "profile")
    methods = (
        "regular",
        "pair128",
        "segmented",
        "sample1024",
        "half",
        "compact",
        "sampled",
    )
    assert len(profiles) == len(TIMED) * len(panels) * (len(methods) + 2)
    for g, panel in panels.items():
        n = panel["n"]
        for i in map(str, TIMED):
            ref = profiles[g, "regular", i]
            for k in (*methods, "bytes4", "chars4"):
                r = profiles[g, k, i]
                assert int(r["n"]) == n
                assert r["tokens"] == ref["tokens"] and r["bytes"] == ref["bytes"]
                verify_error(r, n)
                if g in sizes:
                    target = int(g[4:])
                    assert (target - 6) * n <= int(r["bytes"]) <= target * n
                else:
                    assert int(r["bytes"]) == panel["bytes"]
                    if k != "sample1024":
                        old = existing[g, k, i]
                        assert all(
                            r[f] == old[f]
                            for f in (
                                "tokens",
                                "absolute",
                                "signed",
                                "outside5",
                                "outside10",
                                "exact_fallback",
                            )
                        )
                if k in ("sampled", "sample1024"):
                    f = int(r["exact_fallback"])
                    assert 0 <= f <= n
                    limit = 131076 if k == "sampled" else 4100
                    if g in sizes and int(g[4:]) < limit:
                        assert f == n
                    if f == n:
                        assert int(r["absolute"]) == 0
                else:
                    assert r["exact_fallback"] == ""
    matched(panels, profiles, "scale_first", methods, len(methods))


def gather():
    cases = (
        "size16384",
        "size65536",
        "size131072",
        "size262144",
        "size524288",
        "rust",
        "dialogues",
    )
    methods = ("stage", "lane", "edges", "queue")
    times = indexed("gather_first", "group", "profile", "method")
    source = indexed("scale_profiles", "group", "method", "profile")
    assert len(times) == len(cases) * len(TIMED) * 11
    sparse = []
    for g in cases:
        for i in map(str, TIMED):
            exact = times[g, i, "regular"]
            check_time(exact, exact, 11)
            assert float(exact["wape"]) == 0
            for b, key in (("half", "_half"), ("pair128", "")):
                ref = source[g, b, i]
                base = times[g, i, b]
                for m in (b, *(way + key for way in methods)):
                    row = times[g, i, m]
                    check_time(row, exact, 11)
                    assert row["wape"] == ref["wape"] and row["n"] == ref["n"]
                    assert row["n"] == exact["n"] and row["model"] == exact["model"]
                if g in ("size262144", "size524288") or (
                    key and g in ("size65536", "size131072")
                ):
                    sparse.append((g, i, base, key))
    assert len(sparse) == 24
    for k in methods:

        def paired(field, name=k):
            return [
                float(times[g, i, name + key][field]) / float(base[field])
                for g, i, base, key in sparse
            ]

        ratios = paired("first_ns")
        wins = sum(x < 1 for x in ratios)
        saved = 1 - median(ratios)
        energy = 1 - median(paired("first_energy_nj"))
        repeat = wins >= 18 and saved >= 0.15 and energy >= 0
        print(
            f"{k} sparse time saved {saved:.2%}, {wins}/24 wins, energy saved {energy:.2%}. Replicate = {repeat}."
        )


def sensitivity():
    rows = indexed("sensitivity", "stage", "group", "method", "profile")
    for stage, file in (
        ("measured/fresh", "timings"),
        ("followup/first", "followup_first"),
        ("standalone/first", "standalone_first"),
        ("balance/first", "balance_first"),
        ("reads", "reads_timing"),
        ("scale/first", "scale_first"),
        ("gather/first", "gather_first"),
    ):
        comparisons = indexed(file, "group", "method", "profile")
        for (g, k, i), ref in comparisons.items():
            r = rows[stage, g, k, i]
            full = rows[stage, g, "regular", i]
            assert r["trials"] == ref["rotations"]
            assert (
                r["all_ns"] == ref["first_ns"]
                and r["all_ratio"] == ref["first_ns_ratio"]
            )
            assert r["quiet"] == full["quiet"]
            assert 0 <= int(r["quiet"]) <= int(r["trials"])
            if int(r["quiet"]) >= 3:
                assert math.isclose(
                    float(full["quiet_ns"]) / float(r["quiet_ns"]),
                    float(r["quiet_ratio"]),
                    rel_tol=2e-6,
                    abs_tol=2e-6,
                )
            else:
                assert r["quiet_ns"] == r["quiet_ratio"] == ""
    assert len(rows) == 196 + 80 + 216 + 252 + 168 + 364 + 308


def controls():
    spread = indexed("spread", "profile", "group", "layout")
    assert len(spread) == 4 * 4 * 7
    for (i, g, _), r in spread.items():
        rel = float(r["first_ns"]) / float(spread[i, g, "1"]["first_ns"])
        assert abs(rel - float(r["first_vs_1m"])) < 0.00008
        assert float(r["min_first"]) <= float(r["first_ns"]) <= float(r["max_first"])
    for r in read("tags"):
        assert int(r["lanes"]) * (4 + int(r["bits"])) <= 64
        assert int(r["false"]) <= int(r["hits"]) <= int(r["segments"])
        assert (
            abs(100 * int(r["absolute"]) / int(r["tokens"]) - float(r["wape"]))
            < 0.000001
        )
    for r in read("validation"):
        assert (int(r["cells"]) == int(r["within5"])) == (float(r["worst_wape"]) <= 5)
    guard = json.loads((RESULTS / "guard.json").read_bytes())
    runs = read("guard")
    for field in ("accepted", "discarded", "within15"):
        assert sum(int(r[field]) for r in runs) == guard[field]
    for key, limit in (
        ("background_peak", 0.18),
        ("pre_peak", 0.15),
        ("max_gap_s", 0.60),
    ):
        assert max(float(r[key]) for r in runs) == guard[key] <= limit
    assert all(r["builders_peak"] == r["other_tests_peak"] == "0" for r in runs)
    assert next(r for r in runs if r["stage"] == "measured/fresh")["accepted"] == "196"
    for stage, n in (
        ("followup/first", 160),
        ("followup/isolated", 80),
        ("standalone/first", 216),
        ("standalone/isolated", 216),
        ("standlaunch", 24),
        ("filter", 432),
        ("ordered", 480),
        ("balance/first", 252),
        ("reads", 168),
        ("scale/first", 364),
        ("gather/first", 308),
    ):
        assert next(r for r in runs if r["stage"] == stage)["accepted"] == str(n)
    binaries = [v for k, v in guard.items() if k.endswith("binary")]
    assert len(set(binaries)) == len(binaries) == 10
    assert all(len(bytes.fromhex(v)) == 32 for v in binaries)
    assert guard["accepted"] == 3367
    return guard


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    groups = json.loads((HERE / "fresh.json").read_bytes())["inputs"]
    assert sum(x["n"] for x in groups.values()) == 8110
    profiles = errors(groups)
    pairs = latency(groups, profiles)
    extra = followup()
    small = standalone()
    adjusted = balance()
    interaction()
    input_loads()
    by_size()
    gather()
    sensitivity()
    guard = controls()
    n = sum(int(v["both"]) for v in pairs.values())
    print(
        f"Checked {len(profiles)} primary profile results, {len(pairs)} matched "
        f"comparisons ({n} pass both), {extra} follow-up profile results, "
        f"{small} stand-alone and {adjusted} calibration profile results and "
        f"{guard['accepted']} quiet trials."
    )
