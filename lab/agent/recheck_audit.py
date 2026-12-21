"""Recompute long-request findings from the portable tables. No raw corpora needed."""

import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
REPORT = HERE / "results"
PILOT = ("0", "5", "8", "11")
GROUPS = {
    "unsampled": ("size256", "size4096"),
    "close": ("size16384", "size65536", "k48", "k56"),
    "wide": ("k72", "k88", "k104", "k224", "k288"),
    "coding": ("coding",),
    "search": ("search", "literal"),
}
PROFILES = set(json.loads((HERE / "family_labels.json").read_bytes())["profiles"])


def rows(name):
    with (REPORT / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def index(name, *keys):
    data = rows(name)
    answer = {tuple(row[k] for k in keys): row for row in data}
    assert len(answer) == len(data) > 0
    return answer


def near(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6), (a, b)


def guards(name, lengths):
    data = index(name, "stage")
    assert len(data) == len(lengths)
    for (stage,), r in data.items():
        assert int(r["accepted"]) == lengths[stage.rsplit("/", 1)[1]]
        assert int(r["builders_peak"]) == int(r["other_tests_peak"]) == 0
        assert float(r["pre_peak"]) <= 0.15 and float(r["background_peak"]) <= 0.18
        assert float(r["max_gap_s"]) <= 0.6


def timing():
    spec = json.loads((HERE / "recheck_cases.json").read_bytes())
    assert (
        hashlib.sha256((HERE / "RECHECK.md").read_bytes()).hexdigest() == spec["plan"]
    )
    for k, n in (("timing", 128), ("validation", 256), ("final", 512), ("coding", 37)):
        for f in ("records", "plain"):
            assert spec["splits"][k][f]["sizes"]["issues"] == n
    par = index("recheck/parity", "profile")
    assert set(par) == set(product(PROFILES)) and len(par) == 19
    for r in par.values():
        assert int(r["natural"]) == 96 and int(r["stress"]) == 105
        assert int(r["equal"]) == 201 + int(r["controls"])
    guards("recheck/guard", {"first": 896, "idle": 96, "pressure": 96})
    costs = index("recheck/cost", "group", "profile", "phase", "metric")
    absolute = index("recheck/times", "group", "profile")
    groups = {g for members in GROUPS.values() for g in members}
    assert set(absolute) == set(product(groups, PILOT))
    assert set(costs) == set(
        product(
            groups,
            PILOT,
            ("first", "reuse", "pressure"),
            ("ns", "energy_nj", "cpu_ns", "cycles", "instructions"),
        )
    )
    for (g, p, phase, metric), r in costs.items():
        assert int(r["rounds"]) == 16 and 0 <= int(r["quiet"]) <= 16
        assert int(r["n"]) == int(absolute[g, p]["n"])
        for k in ("before", "after"):
            near(r[k + "_both"], absolute[g, p][f"{k}_{phase}_{metric}"])
        near(r["pooled"], float(r["after_both"]) / float(r["before_both"]))
        near(
            r["ratio"],
            math.sqrt(
                math.prod(
                    float(r["after_" + k]) / float(r["before_" + k])
                    for k in ("before", "after")
                )
            ),
        )
    report = index("recheck/summary", "class")
    assert set(report) == set(product(GROUPS))
    for name, members in GROUPS.items():
        r = report[name,]
        for phase, metric in product(
            ("first", "reuse", "pressure"),
            ("ns", "energy_nj", "cycles", "instructions"),
        ):
            v = [costs[g, p, phase, metric] for g, p in product(members, PILOT)]
            near(r[phase + "_" + metric], median(float(t["ratio"]) for t in v))
            if phase == "first":
                near(r["pooled_" + metric], median(float(t["pooled"]) for t in v))
                if metric == "ns":
                    wins = sum(float(t["ratio"]) < 1 for t in v)
                    assert wins == int(r["wins"]) and len(v) == int(r["pairs"])
                    quiet = [float(t["quiet_pooled"]) for t in v if t["quiet_pooled"]]
                    assert len(quiet) == int(r["quiet"])
                    if quiet:
                        near(r["quiet_ns"], median(quiet))
        t = float(r["first_ns"])
        ok = (
            (t <= 0.85 and 4 * int(r["wins"]) >= 3 * int(r["pairs"]))
            if name in ("search", "wide")
            else t <= 1.05
        )
        assert int(r["pass_latency"]) == int(ok)
        assert int(r["energy_flag"]) == int(float(r["first_energy_nj"]) > 1.1)
        print(name, "pass" if ok else "fail", f"{1 - t:.1%} time saved")
    singles = index("recheck/individual", "group", "profile", "mib")
    assert set(singles) == set(
        product(("search", "literal", "coding"), PILOT, ("0", "32"))
    )
    for r in singles.values():
        assert int(r["rounds"]) == 8 and int(r["n"]) == 32
        assert 0 <= int(r["wins"]) <= 32
        for k in ("p50", "p95"):
            near(
                r["ratio_" + k],
                int(r["after_" + k + "_ns"]) / int(r["before_" + k + "_ns"]),
            )


def errors(r):
    assert int(r["n"]) > 0 and int(r["tokens"]) > 0
    assert int(r["absolute"]) >= abs(int(r["signed"]))
    for key, value in (("wape", "absolute"), ("bias", "signed")):
        near(r[key], 100 * int(r[value]) / int(r["tokens"]))
    assert 0 <= float(r["p50"]) <= float(r["p95"]) <= float(r["p99"])
    assert max(float(r[s + "_pct"]) for s in ("under", "over")) >= float(r["p99"])
    for s in ("under", "over"):
        assert 0 <= int(r[s + "10"]) <= int(r[s + "5"]) <= int(r["n"])
        assert bool(int(r[s + "512"])) == (int(r["worst_" + s]) >= 512)


def probe():
    v = index("probe/errors", "panel", "pack", "sample")
    assert len(v) == 3 * 6 * 14
    for (g, k, m), r in v.items():
        errors(r)
        assert r["tokens"] == v[g, "w0-b1", "current"]["tokens"]
        if m == "scan":
            assert float(r["diff_vs_scan"]) == int(r["max_vs_scan"]) == 0
    print(len(v), "development comparisons checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    probe()
    timing()
