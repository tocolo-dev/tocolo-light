"""Compare learned table bytes in the unchanged Rust worker on earlier cohorts."""

import argparse
import csv
import itertools
from concurrent.futures import ThreadPoolExecutor

import adapt_domains as domains
import adapt_eval
import adapt_inputs as inputs
import adapt_screen
import adapt_worker as rust
import agent_counts as ac
import language_cases as cases
import language_eval
import language_screen as screen
import literal_fit as fit
import numpy as np
from build import digest, verify_export
from cache_lab import csv_out
from traces import REPORT
from truth import MODELS

KEYS = (cases.CHOICE, *fit.RULES)
PANELS = {
    **adapt_screen.DEV,
    **{f"updates{n}": adapt_eval.panel(n) for n in inputs.HORIZONS},
    **{name: language_eval.panel(name) for name in cases.FORMATS},
}
OTHER = (*domains.SUITES, *cases.SUITES)


def pack(k, i):
    return screen.table(k, i) if k in cases.KEYS else fit.table(k, i)


def ordinary(name):
    if name in cases.SUITES:
        folder = cases.ROOT / name
        file = folder / "cases.json"
        meta = cases.meta()["suites"][name]
        assert digest(file) == meta["hashes"]["cases.json"]
    else:
        file = domains.OUT / (name + ".json")
        meta = inputs.read(domains.MANIFEST)["suites"][name]
        assert digest(file) == meta["text"]
    labels = {}
    for i in MODELS:
        if name in cases.SUITES:
            data = inputs.read(cases.ROOT / name / f"counts-{i}.json")
            assert data["meta"] == language_eval.fingerprint(name, i)
        else:
            data = inputs.read(domains.OUT / f"{name}-{i}.json")
            assert data["meta"]["worker"] == digest(rust.EXE)
        labels[i] = {k: np.asarray(v) for k, v in data["counts"].items()}
    return file, labels


def compare(jobs, rules=KEYS, weights=pack, output="literal"):
    verify_export()
    rust.check()
    fit.check()
    keys = list(itertools.product(MODELS, rules))
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, panel in PANELS.items():
            labels = {i: ac.read(i, panel) for i in MODELS}

            def replay(key, name=name, panel=panel, labels=labels):
                return screen.coding(name, *key, panel, labels, weights)

            for part in pool.map(replay, keys):
                rows.extend(part)
            print("checked", name, flush=True)
        for name in OTHER:
            path, labels = ordinary(name)

            def whole(key, name=name, path=path, labels=labels):
                return screen.ordinary(name, *key, path, labels, weights)

            rows.extend(pool.map(whole, keys))
            print("checked", name, flush=True)
    csv_out(output + "_screen.csv", rows, REPORT)


def summary(rules=KEYS, output="literal"):
    with (REPORT / (output + "_screen.csv")).open() as f:
        raw = list(csv.DictReader(f))
    rows = []
    for k in rules:
        group = [r for r in raw if r["method"] == k]
        row = {"method": k}
        for tag, metric, panels in [
            ("records", "delta", set(PANELS) - {"plain"}),
            ("plain", "delta", {"plain"}),
            ("final", "end", set(PANELS) - {"plain"}),
            ("plain_final", "end", {"plain"}),
            *((key, "other", {key}) for key in OTHER),
        ]:
            all_profiles = [
                r for r in group if r["panel"] in panels and r["metric"] == metric
            ]
            assert len(all_profiles) == len(panels) * 5
            primary = [r for r in all_profiles if r["profile"] != "10"]

            def total(field, items=primary):
                return sum(int(r[field]) for r in items)

            y = total("tokens")
            row.update(
                {
                    tag: round(100 * total("abs_error") / y, 6),
                    tag + "_bias": round(100 * total("signed_error") / y, 6),
                    tag + "_worst": max(float(r["wape_pct"]) for r in all_profiles),
                    tag + "_under10": total("under10"),
                    tag + "_severe": total("severe"),
                    tag + "_largest": max(int(r["largest_under"]) for r in primary),
                }
            )
        rows.append(row)
    csv_out(output + "_summary.csv", rows, REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    compare(p.parse_args().jobs)
    summary()
