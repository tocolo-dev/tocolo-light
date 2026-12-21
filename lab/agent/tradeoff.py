"""Freeze one selection from development data under TRADEOFF.md."""

import argparse
import csv
from math import prod
from statistics import geometric_mean

import challenge
import nonascii_cases
import recheck_cases
import recheck_truth
import smith_cases
import trial_source
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from residual_cases import pin
from traces import HERE, REPORT

PLAN = HERE / "TRADEOFF.md"
OUTPUT = challenge.OUTPUT
DECISION = OUTPUT / "selection.csv"


def rows(file, *fields):
    with file.open() as src:
        values = list(csv.DictReader(src))
    result = {tuple(v[k] for k in fields): v for v in values}
    assert len(result) == len(values) > 0
    return result


def ranking():
    costs = rows(OUTPUT / "summary.csv", "panel", "method")
    estimates = rows(OUTPUT / "accuracy.csv", "group", "method")
    perturb = rows(REPORT / "positions/summary.csv", "group", "method", "metric")
    results = []
    for k in challenge.METHODS:
        ratios = []
        ok = True
        better = True
        stable = []
        for panel in ("coding", "search", "validation"):
            base = estimates[panel, "before"]
            row = estimates[panel, k]
            for metric in ("wape", "p99", "token_tail"):
                val = float(row[metric]) / float(base[metric])
                ratios.append(val)
                if panel != "coding":
                    ok &= val < 1 if metric == "token_tail" else val <= 0.8
                    if metric != "token_tail":
                        better &= val < 1
                if k == "after":
                    stable.append(1.0)
                elif (panel, k, metric) in perturb:
                    a = perturb[panel, k, metric]
                    b = perturb[panel, "before", metric]
                    assert float(a["current"]) == float(estimates[panel, k][metric])
                    stable.append(float(a["median"]) / float(b["median"]))
        search, coding = [costs[g, k] for g in ("search", "coding")]
        t1, t2 = (float(g["before_first_ns_ratio"]) for g in (search, coding))
        speed = t1 <= 0.85 and t2 <= 1.05
        elapsed = geometric_mean((t1, t2))
        energy = geometric_mean(
            float(g["before_first_energy_nj_ratio"]) for g in (search, coding)
        )
        err = score = without = ""
        if stable:
            assert len(ratios) == len(stable) == 9
            err = geometric_mean(ratios + stable)
            without = prod((elapsed, err)) ** 0.5
            score = without**0.75 * energy**0.25
        else:
            assert k.startswith("solo") and not ok
        r = estimates["validation", k]
        results.append(
            {
                "method": k,
                "qualified": int(speed and ok),
                "speed": int(speed),
                "accuracy": int(ok),
                "improved": int(better),
                "search_ns": search["first_ns"],
                "coding_ns": coding["first_ns"],
                "search_ratio": t1,
                "coding_ratio": t2,
                "search_wape": estimates["search", k]["wape"],
                "coding_wape": estimates["coding", k]["wape"],
                "validation_wape": r["wape"],
                "validation_p99": r["p99"],
                "validation_max_under": r["worst_under"],
                "validation_max_over": r["worst_over"],
                "time_ratio": elapsed,
                "energy_ratio": energy,
                "error_ratio": err,
                "score": score,
                "without_energy": without,
            }
        )
    return results


def select(results, metric):
    for label, match in (
        ("met", lambda r: r["qualified"]),
        ("improved_only", lambda r: r["speed"] and r["improved"]),
        ("exploratory", lambda r: True),
    ):
        cells = [r for r in results if r[metric] != "" and match(r)]
        if cells:
            return label, min(cells, key=lambda r: (r[metric], r["method"]))["method"]
    raise ValueError("Missing candidates")


def choice(table):
    status, k = select(table, "score")
    recipe = challenge.METHODS[k]
    return {
        "plan": digest(PLAN),
        "split": digest(recheck_cases.META),
        "transfer": digest(smith_cases.META),
        "nonascii": digest(nonascii_cases.META),
        "confirmation": digest(HERE / "HEAD_TO_HEAD.md"),
        "limits": digest(HERE / "LIMITS.md"),
        "screen": digest(HERE / "CHALLENGE.md"),
        "ranking": digest(DECISION),
        "tables": digest(trial_source.FITS[recipe["fit"]].PINS),
        "selected": "chosen",
        "method": k,
        "without_energy": select(table, "without_energy")[1],
        "status": status,
        "recipe": recipe,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("preview", "freeze", "check"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    table = ranking()
    if args.op != "check":
        csv_out("selection.csv", table, OUTPUT)
    decision = choice(table)
    if args.op == "freeze":
        pin(recheck_truth.CHOICE, decision)
    if args.op != "preview":
        assert read(recheck_truth.CHOICE) == decision
    print(
        decision["status"],
        decision["method"],
        "without energy",
        decision["without_energy"],
    )
