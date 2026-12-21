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


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    a = parser.parse_args()
    training()
    check_counts("validation", {"validation": 256})
    if not a.development_only:
        timing()
        check_counts(
            "final", {"final": 512, "coding": 37, "smith": 512, "transfer": 512}
        )
