"""Join each native timing to the accuracy of exactly the same histories."""

import argparse
import csv
from pathlib import Path

import adapt_times
import agent_counts as ac
import agent_times
import confirm
import language_eval
import linked
import linked_time
import numpy as np
import residual_eval
import warning_eval
from cache_lab import csv_out
from traces import ISSUES, REPORT, TIMED
from truth import MODELS

FINAL = language_eval.prospect().panel("records")
PANEL = {
    "first": ac.FIRST,
    "confirmation": confirm.NEXT,
    "integrated": confirm.NEXT,
    "residual": residual_eval.PANEL,
    "repetition": warning_eval.PANEL,
    "adapt32": adapt_times.SOURCE,
    "prospect": FINAL,
}
OPERATIONS = {
    "first": agent_times.OPS,
    "confirmation": {"whole": confirm.WHOLE, "advance": confirm.UPDATE},
    "integrated": {"advance": tuple(k for k in linked_time.METHODS if k != "regular")},
    "residual": {"advance": residual_eval.UPDATES},
    "repetition": {"advance": warning_eval.UPDATES},
    "adapt32": adapt_times.OPS,
    "prospect": adapt_times.FINAL_OPS,
}


def observed(root: Path):
    with (root / "times.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {
        (
            int(r["profile"]),
            r.get("operation", "advance"),
            int(r.get("writes", 1)),
            r["method"],
        ): r
        for r in rows
    }
    assert len(data) == len(rows)
    return data


def metrics(label, study, accuracy_only):
    n = ISSUES if label == "repetition" else TIMED
    integrated = label == "integrated"
    if integrated:
        _, values = linked_time.inputs()
    if not accuracy_only:
        times = observed(linked.OUTPUT if integrated else study.output)
    covered = set()
    for i in MODELS:
        targets = ac.read(i, study)
        actual = targets["truth"][:n]
        for op, methods in OPERATIONS[label].items():
            metric, baseline = (
                ("end", "regular") if op == "whole" else ("delta", "stream")
            )
            for writes in linked_time.WRITES if integrated else (1,):
                for k in methods:
                    if integrated:
                        estimate = (
                            np.array(values[i, writes][k]).reshape(-1, n).T[:, ::writes]
                        )
                    else:
                        estimate = targets[k][:n]
                    assert estimate.shape == actual.shape
                    a, b = ac.comparison(actual, estimate)[metric]
                    v = ac.stats(a, b)
                    if k == baseline:
                        assert v["different"] == 0
                    info = {
                        "panel": label,
                        "profile": i,
                        "operation": op,
                        "writes": writes,
                        "method": k,
                        "compared_with": baseline,
                        "metric": metric,
                        "histories": n,
                        "items": v["observations"],
                        **{
                            j: v[j]
                            for j in (
                                "tokens",
                                "wape_pct",
                                "bias_pct",
                                "p95_abs",
                                "under10",
                                "largest_under",
                            )
                        },
                    }
                    if accuracy_only:
                        yield info
                        continue
                    key = i, op, writes, k
                    t = times[key]
                    covered.add(key)
                    base = times[i, op, writes, baseline]

                    # Integrated rows are per individual write. Convert all
                    # of them to a whole addition for direct comparisons.
                    def duration(field, t=t, writes=writes):
                        return round(writes * float(t[field]), 4)

                    speed = float(t["speed"])
                    assert abs(speed - float(base["ns"]) / float(t["ns"])) < max(
                        0.001, 0.0002 * speed
                    )
                    energy = float(t["energy_nj"])
                    quiet = t.get("quiet", t.get("timed_within10"))
                    assert quiet is not None
                    s = times.get((i, "seed", 1, k)) if op == "advance" else None
                    yield {
                        **info,
                        "ns_per_write": t["ns"] if op == "advance" else "",
                        **{
                            k: duration(k)
                            for k in (
                                "ns",
                                "cpu_ns",
                                "energy_nj",
                                "noop_nj",
                                "instructions",
                                "cycles",
                            )
                        },
                        "speed": t["speed"],
                        "energy_ratio": round(float(base["energy_nj"]) / energy, 5)
                        if energy
                        else "",
                        "quiet": quiet,
                        "quiet_speed": t["quiet_speed"],
                        "passes": int(speed >= 10 and v["wape_pct"] <= 5),
                        "seed_ns": s["ns"] if s else t.get("seed_ns", ""),
                        "setup_ns": t["setup_ns"],
                        "from_scratch_speed": t.get("from_scratch_speed", ""),
                        "from_scratch_episode_ns": t.get("from_scratch_episode_ns", ""),
                        "from_scratch_energy_nj": t.get("from_scratch_energy_nj", ""),
                    }
    if not accuracy_only:
        assert covered == {k for k in times if k[1] != "seed"}


def main(accuracy_only):
    entries = []
    for label, panel in PANEL.items():
        values = list(metrics(label, panel, accuracy_only))
        print(label, len(values), flush=True)
        if label in ("adapt32", "prospect"):
            with (panel.output / "timed_errors.csv").open() as f:
                prior = {
                    (int(r["profile"]), r["method"], r["metric"]): r
                    for r in csv.DictReader(f)
                }
            for r in values:
                prev = prior[r["profile"], r["method"], r["metric"]]
                assert prev["wape_pct"] == str(r["wape_pct"])
        entries.extend(values)
    assert len(entries) == 660
    if not accuracy_only:
        csv_out("matched.csv", entries, REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--accuracy-only", action="store_true")
    if not __debug__:
        raise RuntimeError("Enable checks")
    main(p.parse_args().accuracy_only)
