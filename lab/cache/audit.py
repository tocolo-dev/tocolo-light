"""Cross-check the committed aggregates. Requires only standard-library Python.

Run without local datasets or weights. The private observer trace is rechecked
by guard_report.py on the measurement host. This file checks internal consistency.
"""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TIMED = (0, 5, 8, 11)
METHODS = ("regular", "sampled", "compact", "segmented", "sel", "bytes4", "chars4")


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


def errors(groups):
    hashes = json.loads((HERE / "compact_packs.json").read_bytes())
    assert len(hashes) == len(set(hashes.values())) == 19
    assert all(len(bytes.fromhex(h)) == 32 for h in hashes.values())
    intervals = json.loads((RESULTS / "intervals.json").read_bytes())
    totals = indexed("accuracy", "group", "method")
    profiles = indexed("profiles", "group", "method", "profile")
    sources = indexed("sources", "group", "method", "source")
    assert len(profiles) == len(totals) * len(hashes)
    assert len(totals) == len(groups) * len(METHODS)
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
    assert intervals["commands"]["clusters"] == 192
    for g, panel in groups.items():
        n = panel["n"]
        assert sum(panel["sources"].values()) == n
        assert intervals[g]["draws"] == 4000
        for k in METHODS:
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
            if k in ("compact", "segmented", "sel"):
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
                if k in ("compact", "segmented", "sel"):
                    assert int(row[field]) == sum(int(r[field]) for r in parts)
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


def latency(groups, profiles):
    data = indexed("timings", "group", "method", "profile")
    pairs = indexed("paired", "group", "profile")
    assert len(pairs) == len(groups) * len(TIMED)
    assert len(data) == len(pairs) * len(METHODS)
    for g, panel in groups.items():
        for i in map(str, TIMED):
            full = data[g, "regular", i]
            for k in METHODS:
                m = data[g, k, i]
                a = profiles[g, k, i]
                assert int(m["rotations"]) == 7 and int(m["n"]) == panel["n"]
                assert a["wape"] == m["wape"]
                passed = int(a["tokens"]) >= 20 * int(a["absolute"])
                assert int(m["both"]) == int(
                    passed and float(m["first_ns_ratio"]) >= 10
                )
                assert 0 <= int(m["paired_wins"]) <= 7
                assert (
                    float(m["paired_min"])
                    <= float(m["paired_median"])
                    <= float(m["paired_max"])
                )
                assert (
                    0
                    < float(m["first_min_ns"])
                    <= float(m["first_ns"])
                    <= float(m["first_max_ns"])
                )
                for phase in ("first", "pressure", "reuse"):
                    for field in ("ns", "energy_nj"):
                        key = phase + "_" + field
                        if float(m[key]) > 0:
                            ratio = float(full[key]) / float(m[key])
                            assert math.isclose(
                                ratio,
                                float(m[key + "_ratio"]),
                                rel_tol=0.000002,
                                abs_tol=0.000002,
                            )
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
    return guard


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    groups = json.loads((HERE / "fresh.json").read_bytes())["inputs"]
    assert sum(x["n"] for x in groups.values()) == 8110
    profiles = errors(groups)
    pairs = latency(groups, profiles)
    guard = controls()
    n = sum(int(v["both"]) for v in pairs.values())
    print(
        f"Checked {len(profiles)} profile results, {len(pairs)} matched comparisons ({n} pass both), {guard['accepted']} quiet trials."
    )
