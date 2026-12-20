"""Join time, energy, and accuracy only for identical texts and profiles."""

import csv
from collections import defaultdict

import numpy as np
from accuracy import REPORT, write_csv
from labels import EXACT, PILOT, PROFILES, group_counts, model

PROFILE = {model(i): PROFILES[i][0] for i in PILOT}


def read(file):
    with (REPORT / file).open() as f:
        return list(csv.DictReader(f))


def screen(include_short):
    """Check the same threshold rule on all profiles, also for the new candidates."""
    groups = {
        "everyday": (32, 128),
        "longform": (8192,),
        "test_commands": (16,),
        "test_mixed": (32, 128, 1024),
        "test_rust": (1024,),
        "test_documents": (8192,),
    }
    if include_short:
        groups.update(
            short_commands=(16,),
            short_clinc=(16,),
            short_prompts=(16, 32),
            short_mixed=(32, 128, 1024),
        )
    rows = []
    for group, caps in groups.items():
        tag = "heldout" if group.startswith("test_") else "validation"
        methods = ("sel", "five", "specialized", "hybrid", "bytes4")
        if group.startswith("short_"):
            tag = "short"
            methods = ("sel", "five", "segmented", "long4096", "bytes4")
        a = [group_counts(tag, i, group) for i in EXACT]
        for scope, count in (("o200k", 1), ("all", len(a))):
            assert EXACT[0] == 0
            y = np.stack([r["y"] for r in a[:count]])
            for cap in caps:
                for name in methods:
                    z = np.stack([r[name] for r in a[:count]])
                    verify = (10 * z > 9 * cap) & (10 * z <= 11 * cap)
                    rows.append(
                        {
                            "group": group,
                            "limit": cap,
                            "profiles": scope,
                            "method": name,
                            "n": y.size,
                            "fits": int((y <= cap).sum()),
                            "raw_false_accept": int(((z <= cap) & (y > cap)).sum()),
                            "raw_false_reject": int(((z > cap) & (y <= cap)).sum()),
                            "checked_near_limit": int(verify.sum()),
                            "false_accept_after_check": int(
                                ((10 * z <= 9 * cap) & (y > cap)).sum()
                            ),
                            "false_reject_after_check": int(
                                ((10 * z > 11 * cap) & (y <= cap)).sum()
                            ),
                        }
                    )
    write_csv("screen.csv", rows)


def main():
    if not __debug__:
        raise RuntimeError("Use checks")
    errors = {}
    for tag in ("validation", "heldout", "repeat", "short", "contexts"):
        if (
            tag in ("repeat", "short", "contexts")
            and not (REPORT / f"{tag}_families.csv").exists()
        ):
            continue
        for row in read(f"{tag}_families.csv"):
            errors[tag, row["group"], row["profile"], row["method"]] = (
                float(row["wape"]),
                int(row["at_most5"]),
            )
    for row in read("by_size.csv"):
        errors["by_size", row["group"], PROFILE[model(0)], row["method"]] = (
            float(row["wape"]),
            int(row["profiles_at_most5"]),
        )
    if (REPORT / "alternatives.csv").exists():
        for row in read("alternatives.csv"):
            if row["profile"] == PROFILE[model(0)]:
                errors["alternatives", row["group"], row["profile"], row["method"]] = (
                    float(row["wape"]),
                    int(row["profiles_at_most5"]),
                )
    by_job = defaultdict(dict)
    for row in read("timings.csv"):
        if row["stage"] in (
            "profiles",
            "curve",
            "sealed",
            "compare",
            "serial",
            "alternatives",
            "replication",
            "short",
            "contexts",
        ):
            job = row["stage"], row["group"], row["model"]
            assert row["method"] not in by_job[job]
            by_job[job][row["method"]] = row
    records = []
    for (stage, group, name), methods in by_job.items():
        dataset = (
            "heldout"
            if group.startswith("test_")
            else ("by_size" if group.startswith("size") else "validation")
        )
        profile = PROFILE[name]
        corpus = group.removeprefix("test_")
        if stage in ("alternatives", "contexts"):
            dataset, corpus = stage, group
        elif stage == "replication":
            dataset, corpus = "repeat", group.removeprefix("repeat_")
        elif stage == "short":
            dataset, corpus = "short", group.removeprefix("short_")
        baseline = methods["regular"]
        for method, row in methods.items():
            assert row["n"] == baseline["n"]
            if dataset == "validation" and method in ("regular", "sampled"):
                # Every warm run compared the returned counts with the labels.
                wape, passed = 0.0, 1
            else:
                wape, passed = errors[dataset, corpus, profile, method]
            t = float(row["wall_ns"])
            cost = float(row["estimated_uJ"])
            ratio = float(baseline["wall_ns"]) / t
            goal = int(passed and ratio >= 10)
            records.append(
                {
                    "stage": stage,
                    "group": group,
                    "profile": profile,
                    "model": name,
                    "method": method,
                    "n": row["n"],
                    "wape": wape,
                    "ns": t,
                    "estimated_uJ": cost,
                    "speedup_over_regular": round(ratio, 4),
                    "regular_energy_divided_by_method": round(
                        float(baseline["estimated_uJ"]) / cost, 4
                    ),
                    "ns_saved_per_call": round(float(baseline["wall_ns"]) - t, 4),
                    "tenfold_and_wape_at_most5": goal,
                }
            )
    write_csv("paired.csv", records)
    screen(any(r["stage"] == "short" for r in records))


if __name__ == "__main__":
    main()
