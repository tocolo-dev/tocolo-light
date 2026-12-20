"""Check the published aggregates with the Python standard library alone.

No private data, local observer trace or Rust artifacts required. This catches
inconsistent reports. It cannot authenticate a run or reconstruct a trace.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from quiet import GAP, LIMIT, PRE

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "results"


def rows(name):
    with (REPORT / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def audit_load():
    main, single, repeat = rows("monitor"), rows("isolated_monitor"), rows("clear")
    info = json.loads((REPORT / "load.json").read_bytes())
    assert len(main) == info["accepted"]
    assert sum(int(x["discarded"]) for x in main) == info["discarded"]
    for k in ("pre_peak", "background_peak", "host_peak", "max_gap_s"):
        assert max(float(x[k]) for x in main) == info[k]
    assert (
        median(float(x["background_mean"]) for x in main)
        == info["median_trial_background_mean"]
    )
    passes = rows("passes_monitor")
    assert len(repeat) == 16 and len(single) == 24 and len(passes) == 48
    extra = single + repeat + passes
    assert all(int(r["clear_30s"]) == 1 for r in extra)
    for x in main + extra:
        assert int(x["builders_peak"]) == int(x["other_tests_peak"]) == 0
        assert 0 <= float(x["pre_peak"]) <= PRE
        assert 0 <= float(x["background_peak"]) <= LIMIT
        assert 0 < float(x["max_gap_s"]) <= GAP
        assert int(x["samples"]) > 1 and int(x["logical_cpus"]) > 0
        assert len(bytes.fromhex(x["binary"])) == 32
    warm = defaultdict(list)
    for x in main:
        if x["stage"] not in ("startup", "first_count"):
            warm[x["stage"], x["group"], x["model"]].append(int(x["index"]))
    assert all(sorted(ids) == [0, 1, 2] for ids in warm.values())
    assert set(warm) == {(x["stage"], x["group"], x["model"]) for x in rows("timings")}
    n = len(main) + len(extra)
    print(f"Load limits and zero observed overlaps checked for {n} groups.")


def audit_accuracy(tag, manifest):
    sizes = json.loads((ROOT / f"{manifest}.json").read_bytes())["inputs"]
    data = defaultdict(dict)
    for x in rows(tag + "_families"):
        key = x["group"], x["method"]
        assert x["profile"] not in data[key]
        err, tokens = int(x["absolute_error"]), int(x["tokens"])
        assert abs(float(x["wape"]) - 100 * err / tokens) <= 0.00000051
        assert int(x["at_most5"]) == int(20 * err <= tokens)
        data[key][x["profile"]] = x
    counts = {}
    for x in rows(tag):
        g, k = x["group"], x["method"]
        n = sizes[g]["n"]
        assert n == int(x["strings"]) and n * 19 == int(x["evaluations"])
        cells = list(data.pop((g, k)).values())
        assert len(cells) == 19
        total = sum(int(z["tokens"]) for z in cells)
        error = sum(int(z["absolute_error"]) for z in cells)
        assert total == int(x["reference_tokens"])
        assert abs(100 * error / total - float(x["wape"])) <= 0.0000051
        assert sum(int(z["at_most5"]) for z in cells) == int(x["profiles_at_most5"])
        if k == "regular":
            assert error == 0
            counts[g] = n * len(cells)
    assert not data and counts.keys() == sizes.keys()
    return sum(counts.values())


def audit_pairs():
    raw = {
        (x["stage"], x["group"], x["model"], x["method"]): x for x in rows("timings")
    }
    pairs = rows("paired")
    for x in pairs:
        job = (x["stage"], x["group"], x["model"])
        row = raw[(*job, x["method"])]
        full = raw[(*job, "regular")]
        assert row["n"] == full["n"] == x["n"]
        assert row["wall_ns"] == x["ns"] and row["estimated_uJ"] == x["estimated_uJ"]
        ratio = float(full["wall_ns"]) / float(x["ns"])
        energy = float(full["estimated_uJ"]) / float(x["estimated_uJ"])
        assert round(ratio, 4) == float(x["speedup_over_regular"])
        assert round(energy, 4) == float(x["regular_energy_divided_by_method"])
        assert int(x["tenfold_and_wape_at_most5"]) == int(
            ratio >= 10 and float(x["wape"]) <= 5
        )
    selected = [
        x for x in pairs if x["stage"] == "short" and x["method"] == "segmented"
    ]
    passed = sum(int(x["tenfold_and_wape_at_most5"]) for x in selected)
    assert len(selected) == 16
    ratios = {(x["group"], x["model"]): x["speedup_over_regular"] for x in selected}
    for r in rows("clear"):
        assert ratios.pop((r["group"], r["model"])) == r["original_speedup"]
        assert int(r["repeat_tenfold"]) == int(
            float(r["regular_ns"]) >= 10 * float(r["segmented_ns"])
        )
    assert not ratios
    sweeps = rows("passes")
    assert len(sweeps) == 48
    for r in sweeps:
        match = raw["short", r["group"], r["model"], r["method"]]
        assert match["n"] == r["n"]
        assert (
            float(r["fastest_first_ns"])
            <= float(r["first_ns"])
            <= float(r["slowest_first_ns"])
        )
    print(
        f"Checked {len(pairs)} matched costs. Segmented met both goals in {passed}/16."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    audit_load()
    total = sum(
        audit_accuracy(tag, manifest)
        for tag, manifest in (
            ("heldout", "reserve"),
            ("repeat", "replication"),
            ("short", "short_inputs"),
            ("contexts", "context_inputs"),
        )
    )
    print(f"Checked aggregates for {total:,} comparisons with independent counts.")
    audit_pairs()
