"""Recheck edit and streaming counts, and replay application timings.

The exact reference always sees the full string. The methods with "seam" in
the name only tokenize a short region. Their document count is approximate.
"""

import argparse
import json
import os

import energy
import energy_report
import numpy as np
from accuracy import write_csv, write_json
from build import OUT, PIN, digest
from labels import EDIT, EXACT, PILOT, inputs, model, oracle, validation
from measure import PROCESSES, ROUNDS, observe_idle
from quiet import Gate

SCENES = OUT / "scenes"
RESULTS = OUT / "app_checks"
GROUPS = (
    "characters",
    "blocks",
    "template512",
    "template4096",
    "template32768",
    "template131072",
    "continuous",
    "deltas",
    "stress",
)
REVISIONS = [
    "regular",
    "recount",
    "exact_delta",
    "exact_seam",
    "seam_cold",
    "bytes_delta",
    "base",
    "sel",
    "whole_edit",
    "old_splice",
    "dual_splice",
    "edit",
    "anchor",
    "ready",
    "prepare",
    "site",
    "site_cold",
    "prepare_site",
]
STREAM = ["regular", "tocolo_push", "tocolo_feed", "light_push", "edit_push"]
SCREEN = [
    "regular",
    "fits",
    "sel",
    "light_verify",
    "bytes_verify",
    "light_near",
    "bytes_near",
]
APPLICATIONS = (
    "template32768",
    "template512",
    "template4096",
    "template131072",
    "continuous",
    "deltas",
    "characters",
    "blocks",
    "everyday-32",
    "everyday-128",
    "longform-8192",
)
SITES = (
    "template131072",
    "blocks",
    "characters",
    "template4096",
    "template32768",
    "template512",
)


def scenario(g):
    if "-" in g:
        group, budget = g.rsplit("-", 1)
        return inputs(group), budget, SCREEN
    file = SCENES / (g + ".json")
    if g == "deltas":
        return [file], "stream", STREAM
    return [file], "edit", REVISIONS


def validate():
    RESULTS.mkdir(exist_ok=True)
    for i in EXACT:
        count = oracle(i)
        for g in GROUPS:
            if g not in ("characters", "blocks", "stress") and i not in PILOT:
                continue
            dest = RESULTS / f"{g}-{i}.npz"
            paths, task, methods = scenario(g)
            rows = json.loads(paths[0].read_bytes())
            print(g, model(i), flush=True)
            if task == "edit":
                y = np.asarray(
                    [count(a + t + z) for a, b, z, choices in rows for t in choices]
                )
                base = np.asarray(
                    [
                        value
                        for a, b, z, choices in rows
                        for value in [count(a + b + z)] * len(choices)
                    ]
                )
            else:
                y = np.asarray([count("".join(chunks)) for chunks in rows])
            with energy.worker(str(EDIT), paths, task + ":" + model(i)) as (_, n, call):
                assert len(y) == n
                r = {k: np.asarray(call(k, 0)) for k in methods}
            np.testing.assert_array_equal(y, r["regular"])
            if task == "edit":
                links = [
                    ("base", base),
                    ("prepare", base),
                    ("prepare_site", base),
                    ("site", r["site_cold"]),
                    ("anchor", r["ready"]),
                    ("exact_seam", r["seam_cold"]),
                    ("edit", r["whole_edit"]),
                    ("recount", y),
                ]
            else:
                links = [("tocolo_push", y), ("tocolo_feed", y)]
            for k, target in links:
                np.testing.assert_array_equal(target, r[k], err_msg=f"{i} {g} {k}")
            np.savez(dest, y=y, **r)
        del count


def timed_methods(g, sites):
    paths, spec, methods = scenario(g)
    if sites:
        methods = [
            "regular",
            "recount",
            "exact_seam",
            "seam_cold",
            "anchor",
            "site",
            "site_cold",
            "prepare_site",
        ]
    elif g in ("characters", "blocks"):
        methods = [
            "regular",
            "recount",
            "exact_delta",
            "exact_seam",
            "bytes_delta",
            "sel",
            "old_splice",
            "dual_splice",
            "edit",
            "anchor",
            "ready",
        ]
    elif spec == "edit":
        methods = [
            "regular",
            "recount",
            "exact_delta",
            "exact_seam",
            "bytes_delta",
            "sel",
            "anchor",
            "ready",
            "prepare",
        ]
    return paths, spec, methods


def summarize():
    """Aggregate error in the final count after a change or stream."""
    records = []
    for g in GROUPS:
        ids = EXACT if g in ("characters", "blocks", "stress") else PILOT
        archives = [dict(np.load(RESULTS / f"{g}-{i}.npz")) for i in ids]
        y = np.stack([a["y"] for a in archives])
        for method in archives[0]:
            if method in {"base", "prepare", "prepare_site", "y"}:
                continue
            z = np.stack([a[method] for a in archives])
            delta = z - y
            error = abs(delta)
            records.append(
                {
                    "group": g,
                    "method": method,
                    "profiles": len(ids),
                    "n": y.size,
                    "incorrect": int(np.sum(y != z)),
                    "mae_tokens": round(float(error.mean()), 6),
                    "p95_tokens": int(np.quantile(error, 0.95, method="higher")),
                    "p99_tokens": int(np.quantile(error, 0.99, method="higher")),
                    "max_tokens": int(error.max()),
                    "max_under": int(-delta.min(initial=0)),
                    "max_over": int(delta.max(initial=0)),
                    "off_by_more_than_one": int((error > 1).sum()),
                }
            )
    write_csv("revisions.csv", records)
    write_json("scenes.json", json.loads((SCENES / "manifest.json").read_bytes()))


def trial(read, gate, dest, g, index, sites):
    i = 0
    paths, spec, methods = timed_methods(g, sites)
    file = dest / f"{g}-{i}-{index}.json"
    if file.exists():
        previous = json.loads(file.read_bytes())
        assert previous["binary"] == digest(EDIT) and previous["methods"] == methods
        assert previous["files"] == {p.name: digest(p) for p in paths}
        return

    def run():
        return energy.observe(
            g,
            str(EDIT),
            index,
            read,
            ROUNDS,
            50,
            paths,
            methods,
            model=spec + ":" + model(i),
        )

    with observe_idle():
        r = gate.run(run)
    pred = {k: np.asarray(z) for k, z in r.pop("counts").items()}
    if spec in ("edit", "stream"):
        truth = dict(np.load(RESULTS / f"{g}-{i}.npz"))
        y = truth["y"]
        for k, z in pred.items():
            np.testing.assert_array_equal(truth[k], z)
    else:
        y = (validation(i, g.rsplit("-", 1)[0])["y"] <= int(spec)).astype(np.int64)
        np.testing.assert_array_equal(y, pred["regular"])
        np.testing.assert_array_equal(y, pred["fits"])
        r.update(
            fp={k: int((z > y).sum()) for k, z in pred.items()},
            fn={k: int((z < y).sum()) for k, z in pred.items()},
        )
    r.update(
        binary=digest(EDIT),
        reference=PIN,
        n=len(y),
        total=int(y.sum()),
        methods=methods,
    )
    file.write_text(json.dumps(r))
    print(
        g,
        index,
        " ".join(
            f"{k}={energy_report.timing([r], k, len(y), int(y.sum()))['ns']:.1f}"
            for k in methods
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("validate", "applications", "sites"))
    task = parser.parse_args().task
    if not __debug__:
        raise RuntimeError("Use checks")
    if task == "validate":
        validate()
        return summarize()
    energy_report.ROUNDS = ROUNDS
    energy.OUT = OUT / "task"
    read = energy.meter()
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    sites = task == "sites"
    dest = OUT / "trials" / task
    dest.mkdir(parents=True, exist_ok=True)
    for index in range(PROCESSES):
        for g in SITES if sites else APPLICATIONS:
            trial(read, gate, dest, g, index, sites)


if __name__ == "__main__":
    main()
