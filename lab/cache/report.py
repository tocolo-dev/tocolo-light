"""Summarize the fixed fifth draw. No fitting or private rows in these exports."""

import argparse
import csv
import json
from collections import defaultdict
from statistics import median

import numpy as np
from accuracy import bootstrap, metrics
from build import digest
from cache_lab import HERE, LAB, PILOT, REPORT, csv_out, json_out
from compare import EXE, METHODS
from first_pass import RUNS, TRIALS, signature
from fresh import GROUPS, input_file
from labels import EXACT, PROFILES, model

PANELS = json.loads((HERE / "fresh.json").read_bytes())["inputs"]
SCORED = LAB / "scored"
ESTIMATES = ("compact", "segmented", "sel", "bytes4", "chars4")
PHASES = ("first", "pressure", "reuse")
FIELDS = ("ns", "cpu_ns", "energy_nj", "instructions", "cycles")


def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def stats(y, z):
    delta = z - y
    absolute = np.abs(delta)
    return dict(
        tokens=int(y.sum()),
        absolute=int(absolute.sum()),
        signed=int(delta.sum()),
        **metrics(y.flatten(), z.flatten()),
        over=max(0, int(delta.max())),
        under=max(0, int(-delta.min())),
        outside5=int(np.sum(20 * absolute > y)),
        outside10=int(np.sum(10 * absolute > y)),
    )


def errors():
    archive = {i: dict(np.load(SCORED / f"{i}.npz")) for i in EXACT}
    manifest = json.loads((SCORED / "manifest.json").read_bytes())
    assert manifest["names"] == list(GROUPS)
    assert manifest["packs"] == digest(HERE / "compact_packs.json")
    assert manifest["binary"] == digest(EXE)
    assert manifest["files"] == [PANELS[g]["text_sha256"] for g in GROUPS]
    edges = np.cumsum([0, *[PANELS[g]["n"] for g in GROUPS]])
    for i, block in archive.items():
        np.testing.assert_array_equal(block["slices"], edges)
        np.testing.assert_array_equal(block["regular"], block["y"])
        assert len(block["regular"]) == edges[-1] and set(block["fallback"]) <= {0, 1}
        assert np.all(
            block["sampled"][block["fallback"] == 1]
            == block["regular"][block["fallback"] == 1]
        )
    totals, profiles, sources = [], [], []
    uncertainty = {}
    for j, g in enumerate(GROUPS):
        a, b = edges[j : j + 2]
        records = json.loads(input_file(g, True).read_bytes())
        assert len(records) == b - a
        groups = defaultdict(list)
        for pos, (label, _) in enumerate(records):
            groups[label].append(pos)
        assert {k: len(v) for k, v in groups.items()} == PANELS[g]["sources"]
        counts = {
            k: np.stack([v[k][a:b] for v in archive.values()])
            for k in (*METHODS, "fallback")
        }
        truth = counts["regular"]
        uncertainty[g] = bootstrap(g, truth, counts, records, ESTIMATES)
        for k in METHODS:
            z = counts[k]
            passed = 0
            for ix, i in enumerate(EXACT):
                row = stats(truth[ix], z[ix])
                passed += int(20 * row["absolute"] <= row["tokens"])
                profiles.append(
                    dict(
                        group=g,
                        profile=i,
                        family=PROFILES[i][0],
                        method=k,
                        n=int(b - a),
                        exact_fallback=int(counts["fallback"][ix].sum())
                        if k == "sampled"
                        else "",
                        **row,
                    )
                )
            totals.append(
                dict(
                    group=g,
                    method=k,
                    n=int(b - a),
                    profiles=len(EXACT),
                    under5_cells=passed,
                    **stats(truth, z),
                )
            )
            if k in ("compact", "segmented", "sel"):
                for group, indices in sorted(groups.items()):
                    sources.append(
                        dict(
                            group=g,
                            source=group,
                            method=k,
                            n=len(indices),
                            **stats(truth[:, indices], z[:, indices]),
                        )
                    )
    csv_out("profiles.csv", profiles)
    csv_out("accuracy.csv", totals)
    csv_out("sources.csv", sources)
    json_out(REPORT / "intervals.json", uncertainty)


def measurements(group, i, binary):
    files = [RUNS / f"fresh/{i}-{group}-{idx}.json" for idx in range(TRIALS)]
    trials = []
    for idx, file in enumerate(files):
        row = json.loads(file.read_bytes())
        assert row["job"] == signature(False, i, group, idx, binary)
        assert row["n"] == PANELS[group]["n"]
        data = row["results"]
        assert set(data) == set(METHODS)
        for k in METHODS:
            op = data[k]
            assert min(op["second_ns"], op["third_ns"]) > 0 and op["setup_ns"] >= 0
            for p in PHASES:
                m = op[p]
                assert m["reps"] >= 1 and m["ns"] > 0 and all(m[f] >= 0 for f in FIELDS)
        trials.append(data)
    return trials


def time_summary(trials, method):
    block = [trial[method] for trial in trials]
    v = {k: median(t[k] for t in block) for k in ("setup_ns", "second_ns", "third_ns")}
    for phase in PHASES:
        for field in FIELDS:
            v[f"{phase}_{field}"] = median(t[phase][field] for t in block)
        for field in ("ns", "energy_nj"):
            scale = [t[method][phase][field] for t in trials]
            ratios = [
                t["regular"][phase][field] / den
                for t, den in zip(trials, scale, strict=True)
                if den > 0
            ]
            v[f"{phase}_{field}_ratio"] = (
                median(t["regular"][phase][field] for t in trials) / median(scale)
                if median(scale) > 0
                else None
            )
            if phase == "first" and field == "ns":
                v.update(
                    first_min_ns=min(scale),
                    first_max_ns=max(scale),
                    paired_min=min(ratios),
                    paired_median=median(ratios),
                    paired_max=max(ratios),
                    paired_wins=sum(r >= 10 for r in ratios),
                )
    for field in ("cpu_ns", "energy_nj"):
        v[f"noop_{field}"] = median(t["ipc"][field] for t in block)
    return {k: round(v, 6) if v is not None else None for k, v in v.items()}


def cost():
    binary = digest(EXE)
    accuracy = {
        (r["group"], int(r["profile"]), r["method"]): r
        for r in read(REPORT / "profiles.csv")
    }
    timing, decisions = [], []
    for group in GROUPS:
        for i in PILOT:
            trials = measurements(group, i, binary)
            cells = {k: time_summary(trials, k) for k in METHODS}
            for k, cell in cells.items():
                acc = accuracy[group, i, k]
                y = int(acc["tokens"])
                a = int(acc["absolute"])
                met = cell["first_ns_ratio"] >= 10 and 20 * a <= y
                identity = {
                    "group": group,
                    "profile": i,
                    "model": model(i),
                    "method": k,
                }
                timing.append(
                    dict(
                        **identity,
                        rotations=len(trials),
                        n=PANELS[group]["n"],
                        wape=acc["wape"],
                        both=int(met),
                        **cell,
                    )
                )
                if k == "compact":
                    old = cells["segmented"]
                    full = cells["regular"]
                    saved = full["first_ns"] - cell["first_ns"]
                    win = full["reuse_ns"] - cell["reuse_ns"]
                    decisions.append(
                        dict(
                            **identity,
                            wape=acc["wape"],
                            both=int(met),
                            exact_ns=full["first_ns"],
                            segmented_ns=old["first_ns"],
                            compact_ns=cell["first_ns"],
                            exact_speedup=cell["first_ns_ratio"],
                            old_speedup=round(old["first_ns"] / cell["first_ns"], 5),
                            paired_wins=cell["paired_wins"],
                            saved_ns=round(saved, 4),
                            saved_nj=round(
                                full["first_energy_nj"] - cell["first_energy_nj"], 4
                            ),
                            setup_ns=cell["setup_ns"],
                            reuse_break_even=round(cell["setup_ns"] / win, 2)
                            if win > 0
                            else None,
                        )
                    )
    csv_out("timings.csv", timing)
    csv_out("paired.csv", decisions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("errors", "cost", "both"), default="both", nargs="?"
    )
    if not __debug__:
        raise RuntimeError("Use checks")
    step = parser.parse_args().step
    if step != "cost":
        errors()
    if step != "errors":
        cost()
