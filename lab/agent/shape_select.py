"""Freeze a single set of table weights using the six previous panels only."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import geometric_mean

import medium_cases
import medium_confirm as previous
import medium_time
import numpy as np
import packet_eval
import pair_check
import recheck_truth as labels
import sampling_probe as probe
import shape_cases as cases
import shape_fit as fit
import staging
import trial_source as trial
from adapt_inputs import read
from build import digest, put
from cache_lab import LAB, csv_out
from confirm_build import change
from labels import EXACT, model
from residual_cases import pin
from traces import HERE, REPORT

CRATE = LAB / "shapes-worker"
EXE = CRATE / "target/release/cascade"
OUTPUT = REPORT / "shapes"
BASE = "all0"
SCHEDULE = "step4_1_16_0"
PANELS = (*labels.PANELS[1:], *medium_cases.PANELS)
FORMATS = medium_cases.base.FORMATS


def verify():
    assert previous.choice() == SCHEDULE
    assert read(medium_time.META) == medium_time.signature()
    assert read(previous.META) == previous.signature()
    assert read(fit.PINS) == fit.tables()
    trial.verified()


def build():
    head = staging.main_source().split("    let path = root.join(")[0]
    source = change(
        (HERE / "shape_worker.rs").read_text(),
        "/* methods */",
        ",".join(map(json.dumps, fit.KEYS)),
    )
    put(
        CRATE / "src/main.rs",
        (head + "    run(args, root, i, method);\n}\n" + source).encode(),
    )
    put(
        CRATE / "Cargo.toml",
        change(
            trial.manifest(),
            'path="../packet-worker/core"',
            'path="../medium-worker/core"',
        ).encode(),
    )
    put(CRATE / "Cargo.lock", (HERE / "staging.lock").read_bytes())
    subprocess.run(["cargo", "fmt", "--package", "cascade"], cwd=CRATE, check=True)
    for op, flags in (("clippy", ["--", "-Dwarnings"]), ("build", [])):
        subprocess.run(
            [
                "cargo",
                op,
                "--release",
                "--offline",
                "--locked",
                "--bin",
                "cascade",
                *flags,
            ],
            cwd=CRATE,
            check=True,
        )


def score(i):
    parts = []
    for p in PANELS:
        for name in FORMATS:
            if p in medium_cases.PANELS:
                path = previous.path(p, name) / "text.json"
            else:
                path = labels.folder(p, name) / "text.json"
            raw = subprocess.check_output([EXE, "all:" + model(i), path])
            a = np.frombuffer(raw, dtype="<i8").reshape(-1, len(fit.KEYS))
            np.testing.assert_array_equal(
                a[:, 0], pair_check.values(medium_time.EXE, [path], i, SCHEDULE)
            )
            parts.append(a)
    print("checked", i, flush=True)
    return np.concatenate(parts)


def assess(jobs):
    targets = {}
    checks = {}
    for p in PANELS:
        if p in medium_cases.PANELS:
            x = previous.estimates(p)[0]
            checks[p] = x["new"]
        else:
            x = packet_eval.predictions(p)
            for name in FORMATS:
                path = labels.folder(p, name) / "text.json"
                assert (
                    digest(path)
                    == read(labels.BASE / p / "reference.json")["data"][name][
                        "text.json"
                    ]
                )
        targets[p] = x["regular"]
    assert fit.KEYS[0] == BASE
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        a = np.stack(list(pool.map(score, EXACT)))
    y = np.concatenate(
        [v.transpose(1, 0, 2).reshape(len(EXACT), -1) for v in targets.values()], axis=1
    )
    assert a.shape == (*y.shape, len(fit.KEYS)) and a.min() > 0
    offset = 0
    rows = []
    for p in (*PANELS, "pool"):
        if p == "pool":
            assert offset == y.shape[1]
            span = slice(None)
        else:
            n = targets[p].shape[2] * len(FORMATS)
            span = slice(offset, offset + n)
            offset += n
            if p in checks:
                np.testing.assert_array_equal(
                    a[:, span, 0], checks[p].transpose(1, 0, 2).reshape(len(EXACT), -1)
                )
        for j, k in enumerate(fit.KEYS):
            rows.append(
                {"panel": p, "fit": k, **probe.metrics(y[:, span], a[:, span, j])}
            )
    return rows


def select(rows):
    data = {(r["panel"], r["fit"]): r for r in rows}

    def values(k):
        r = data["pool", k]
        return np.array(
            [
                r["wape"],
                r["p99"],
                r["token_tail"],
                max(r["under_pct"], r["over_pct"]),
                r["under10"] + r["over10"] + 0.5,
            ]
        )

    results = []
    for k in fit.KEYS:
        ratios = values(k) / values(BASE)
        limit = max(data[p, k]["wape"] / data[p, BASE]["wape"] for p in PANELS)
        eligible = (
            k != BASE
            and max(ratios[:2]) <= 1.02
            and limit <= 1.05
            and max(ratios[3:]) < 1
        )
        results.append(
            {
                "fit": k,
                "wape_ratio": ratios[0],
                "p99_ratio": ratios[1],
                "token_tail_ratio": ratios[2],
                "max_ratio": ratios[3],
                "outside10_ratio": ratios[4],
                "worst_panel_wape_ratio": limit,
                "eligible": int(eligible),
                "qualified": int(eligible and ratios[2] <= 0.90),
                "score": geometric_mean(ratios),
            }
        )
    status = "retained"
    winner = BASE
    for check in ("qualified", "eligible"):
        options = [r for r in results if r[check]]
        if options:
            winner = min(options, key=lambda r: (r["score"], r["fit"]))["fit"]
            status = "met" if check == "qualified" else "partial"
            break
    for r in results:
        r["selected"] = int(r["fit"] == winner)
    return results, winner, status


def signature():
    return {
        "plan": digest(cases.PLAN),
        "panels": digest(cases.META),
        "previous": digest(medium_cases.CHOICE),
        "fits": digest(fit.PINS),
        "worker": digest(HERE / "shape_worker.rs"),
        "script": digest(HERE / "shape_select.py"),
        "kernel": digest(HERE / "medium.rs"),
        "accuracy": digest(OUTPUT / "accuracy.csv"),
        "ranking": digest(OUTPUT / "selection.csv"),
    }


def choice():
    c = read(cases.CHOICE)
    assert all(c[k] == v for k, v in signature().items())
    assert c["winner"] in fit.KEYS and (c["winner"] == BASE) == (
        c["status"] == "retained"
    )
    return c["winner"]


def main(jobs):
    verify()
    build()
    rows = assess(jobs)
    table, winner, status = select(rows)
    csv_out("accuracy.csv", rows, OUTPUT)
    csv_out("selection.csv", table, OUTPUT)
    pin(cases.CHOICE, dict(signature(), winner=winner, status=status))
    print(choice(), status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(args.jobs)
