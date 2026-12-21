"""Cost and error on the same locked Rust requests, including both full counters."""

import argparse
import hashlib
import itertools
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import head_growth
import isolated_matrix
import numpy as np
import packet_eval
import pair_check
import recheck
import recheck_truth as labels
import request
import trial_source as trial
from adapt_inputs import read
from application import GAP_MS
from build import control, digest
from cache_lab import PILOT, csv_out
from labels import EXACT
from residual_cases import pin
from sampling_probe import metrics
from traces import HERE, REPORT, ROOT

WORK = ROOT / "head_cost"
OUTPUT = REPORT / "head_cost"
PATHS = {p: WORK / f"{p}.json" for p in head_growth.PANELS}
BINARIES = {
    k: trial.EXE if k in ("chosen", "before", "after") else request.EXE
    for k in (
        "regular",
        "before",
        "sampled",
        "after",
        "hf",
        "chosen",
        "chars4",
        "bytes4",
    )
}
META = WORK / "inputs.json"


def file(i):
    return WORK / f"{i}.json"


def verify_counter():
    # request-worker was compiled before the grouped reads change. Verify that
    # exact worker against its own manifest, including its historical Rust source.
    saved = read(request.FOLDER / "manifest.json")
    ref = request.signature()
    ref["rust"]["segmented"] = hashlib.sha256(
        control("src/v3/segmented.rs", recheck.PRIOR)
    ).hexdigest()
    assert saved == ref
    assert saved["pool"] == 4
    assert saved["length_batch"] == 1024 and saved["gap_ms"] == GAP_MS


def signature():
    return {
        "plan": digest(head_growth.PLAN),
        "choice": digest(labels.CHOICE),
        "matrix": digest(HERE / "isolated_matrix.py"),
        "source": digest(HERE / "head_cost.py"),
        "methods": list(BINARIES),
        "workers": {k: digest(exe) for k, exe in BINARIES.items()},
        "settings": digest(request.FOLDER / "manifest.json"),
        "fit": digest(trial.CHECK),
        "accuracy": {p: digest(packet_eval.BASE / p / "checks.json") for p in PATHS},
        "paths": {p: digest(path) for p, path in PATHS.items()},
        "outputs": {str(i): digest(file(i)) for i in PILOT},
    }


def prepare(jobs):
    trial.verified()
    verify_counter()
    expected = {}
    for p, path in PATHS.items():
        rows = ["".join(r) for r in head_growth.messages(p)]
        actual = [
            list(itertools.islice(labels.texts(p, f), head_growth.N))
            for f in packet_eval.cases.FORMATS
        ]
        assert rows == [actual[j % 2][j] for j in range(head_growth.N)]
        pin(path, rows)
        expected[p] = packet_eval.predictions(p)

    def check(i):
        keys = list(PATHS.values())
        full = request.FIRST.predict(keys, i)
        for k in ("before", "after", "chosen"):
            full[k] = pair_check.values(trial.EXE, keys, i, k)
        np.testing.assert_array_equal(full["pair128"], full["before"])
        np.testing.assert_array_equal(full["regular"], full["hf"])
        mask = full["fallback"] == 1
        np.testing.assert_array_equal(full["sampled"][mask], full["regular"][mask])
        data = {}
        for j, p in enumerate(PATHS):
            d = {k: v[32 * j : 32 * j + 32].tolist() for k, v in full.items()}
            assert set(BINARIES) <= d.keys()
            for k in (
                "regular",
                "sampled",
                "bytes4",
                "chars4",
                "before",
                "after",
                "chosen",
            ):
                a = expected[p][k]
                values = [a[t % 2, list(EXACT).index(i), t] for t in range(32)]
                np.testing.assert_array_equal(values, d[k], err_msg=f"{p}/{i}/{k}")
            data[p] = dict(d, y=d["regular"])
        pin(file(i), data)
        print(i, "verified", 32 * len(PATHS), "counts for each method", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(check, PILOT))
    pin(META, signature())


def accuracy():
    assert read(META) == signature()
    sizes = []
    rows = []
    data = {i: read(file(i)) for i in PILOT}
    for p, path in PATHS.items():
        lengths = [len(s.encode()) for s in read(path)]
        assert len(lengths) == 32
        sizes.append(
            {
                "panel": p,
                "requests": len(lengths),
                "min_bytes": min(lengths),
                "median_bytes": median(lengths),
                "max_bytes": max(lengths),
                "below128k": sum(v < 131072 for v in lengths),
            }
        )
        for i in PILOT:
            ref = data[i][p]
            for k in BINARIES:
                row = metrics(np.array(ref["y"]), np.array(ref[k]))
                rows.append(
                    dict(
                        panel=p,
                        profile=i,
                        method=k,
                        exact_fallback=sum(ref["fallback"]) if k == "sampled" else "",
                        **row,
                    )
                )
    csv_out("inputs.csv", sizes, OUTPUT)
    csv_out("accuracy.csv", rows, OUTPUT)


def report_cost(table):
    by = {(r["group"], r["profile"], r["method"]): r for r in table}
    rows = []
    for p in PATHS:
        for i in PILOT:
            d = read(file(i))[p]
            stats = metrics(np.array(d["y"]), np.array(d["chosen"]))
            chosen = by[p, i, "chosen"]
            r = {
                "panel": p,
                "profile": i,
                "wape": stats["wape"],
                "first_ns": chosen["first_ns"],
                "estimated_nj": chosen["first_energy_nj"],
                "fallback": sum(d["fallback"]),
            }
            for k in ("before", "after", "regular", "sampled", "hf", "chars4"):
                ref = by[p, i, k]
                r[k + "_speedup"] = round(ref["first_ns"] / chosen["first_ns"], 6)
                r[k + "_energy_ratio"] = round(
                    ref["first_energy_nj"] / chosen["first_energy_nj"], 6
                )
            r["target"] = int(r["regular_speedup"] >= 10 and r["wape"] <= 5)
            rows.append(r)
    csv_out("summary.csv", rows, OUTPUT)
    print(sum(r["target"] for r in rows), "of", len(rows), "at 10x and within 5% WAPE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "measure", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "prepare":
        prepare(a.jobs)
    accuracy()
    if a.op != "prepare":
        report_cost(
            isolated_matrix.run(
                WORK,
                OUTPUT,
                PATHS,
                BINARIES,
                {i: read(file(i)) for i in PILOT},
                a.op == "report",
            )
        )
