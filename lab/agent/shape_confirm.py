"""Confirm one preselected table on new issues. Keep predictions and texts local."""

import argparse
import os
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import compare
import medium_confirm as previous
import medium_time
import numpy as np
import packet
import pair_check
import recheck_truth as labels
import sampling_probe as probe
import shape_cases as cases
import shape_fit as fit
import shape_select as screen
import trial_source as trial
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE

WORK = fit.WORK / "confirm"
OUTPUT = screen.OUTPUT / "confirm"
META = WORK / "answers.json"
CONTROLS = {
    "regular": compare.EXE,
    "sampled": compare.EXE,
    "before": trial.EXE,
    "chosen": trial.EXE,
}


def path(p, f):
    return WORK / p / f


def binaries():
    winner = screen.choice()
    assert winner != screen.BASE
    return {**CONTROLS, screen.BASE: screen.EXE, winner: screen.EXE}


def prepare():
    verify_export()
    screen.verify()
    binaries()
    assert trial.choice()["layout"] == "p16q" and trial.choice()["threshold"] == 131072
    for p, f in product(cases.PANELS, screen.FORMATS):
        folder = path(p, f)
        v = ["".join(e) for e in cases.episodes(p, f)]
        assert len(v) == cases.PANELS[p]
        pin(folder / "text.json", v)
        with (
            (folder / "medium.bin").open("wb") as mid,
            (folder / "rest.bin").open("wb") as rest,
        ):
            for s in v:
                b = s.encode()
                (mid if previous.medium(len(b)) else rest).write(
                    struct.pack("<I", len(b)) + b
                )


def scalar(folder, sizes, i, k):
    weights = fit.pack(k, i)
    mid = previous.medium(sizes)
    out = np.zeros_like(sizes)
    x = subprocess.check_output([previous.REF, weights, folder / "medium.bin"])
    out[mid] = np.frombuffer(x, dtype="<i8")
    names = packet.METHODS[1:]
    x = subprocess.check_output([packet.SCALAR, weights, folder / "rest.bin"])
    v = np.frombuffer(x, dtype="<i8").reshape(-1, len(names))
    out[~mid] = np.where(
        sizes[~mid] < 131072, v[:, names.index("calibrated")], v[:, names.index("p16q")]
    )
    return out


def score(job):
    p, f, i = job
    folder = path(p, f)
    data = folder / "text.json"
    texts = read(data)
    sizes = np.array([len(s.encode()) for s in texts])
    counter = labels.counter(i)
    truth = np.array([counter(s) for s in texts], dtype="i8")
    assert truth.shape == (cases.PANELS[p],) and truth.min() > 0
    rows = {}
    for k, exe in binaries().items():
        values = pair_check.values(exe, [data], i, k)
        if k == "regular":
            np.testing.assert_array_equal(values, truth)
        if k == screen.BASE:
            np.testing.assert_array_equal(
                values, pair_check.values(medium_time.EXE, [data], i, screen.SCHEDULE)
            )
        if k not in CONTROLS:
            np.testing.assert_array_equal(values, scalar(folder, sizes, i, k))
        rows[k] = values.tolist()
    pin(folder / f"{i}.json", rows)
    print(p, f, i, len(texts), "verified", flush=True)


def signature():
    return {
        "choice": digest(cases.CHOICE),
        "script": digest(HERE / "shape_confirm.py"),
        "full": PIN,
        "workers": {k: digest(path) for k, path in binaries().items()},
        "scalar": [digest(e) for e in (previous.REF, packet.SCALAR)],
        "data": {
            p: {
                f: {
                    k: digest(path(p, f) / k)
                    for k in (
                        "text.json",
                        "medium.bin",
                        "rest.bin",
                        *(f"{i}.json" for i in EXACT),
                    )
                }
                for f in screen.FORMATS
            }
            for p in cases.PANELS
        },
    }


def estimates(p):
    rows = [[read(path(p, f) / f"{i}.json") for i in EXACT] for f in screen.FORMATS]
    series = {
        k: np.array([[row[k] for row in group] for group in rows], dtype="i8")
        for k in binaries()
    }
    assert all(
        x.shape == (2, len(EXACT), cases.PANELS[p]) and x.min() > 0
        for x in series.values()
    )
    return series


def paired(p, y, a, b, seed):
    # Keep questions, their renderings and all 19 profiles in the same draw.
    x, z = abs(a - y), abs(b - y)

    def sums(arr):
        return arr.sum(axis=(0, 1))

    rng = np.random.default_rng(seed)
    n = y.shape[-1]
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000)
    for name, old, new, denominator in (
        ("wape", x, z, y),
        ("outside5", 20 * x > y, 20 * z > y, np.ones_like(y)),
        ("outside10", 10 * x > y, 10 * z > y, np.ones_like(y)),
        ("under512", y - a >= 512, y - b >= 512, np.ones_like(y)),
    ):
        change = sums(new) - sums(old)
        denom = sums(denominator)
        sim = 100 * (weights @ change) / (weights @ denom)
        low, high = np.quantile(sim, (0.025, 0.975))
        yield {
            "panel": p,
            "metric": name,
            "issues": n,
            "n": y.size,
            "difference": round(100 * change.sum() / denom.sum(), 6),
            "low": round(low, 6),
            "high": round(high, 6),
            "improved": int((new < old).sum()),
            "worsened": int((new > old).sum()),
            "issues_improved": int((change < 0).sum()),
            "issues_worsened": int((change > 0).sum()),
        }


def report():
    assert read(META) == signature()
    scores = {p: estimates(p) for p in cases.PANELS}
    scores["pool"] = {
        k: np.concatenate([a[k] for a in scores.values()], axis=2) for k in binaries()
    }
    rows = []
    changes = []
    for j, (p, data) in enumerate(scores.items()):
        y = data["regular"]
        for k, x in data.items():
            d = abs(x - y)
            rows.append(
                {
                    "panel": p,
                    "method": k,
                    **probe.metrics(y, x),
                    "issues_over5": int((20 * d > y).any(axis=(0, 1)).sum()),
                    "issues_over10": int((10 * d > y).any(axis=(0, 1)).sum()),
                }
            )
        changes.extend(
            paired(p, y, data[screen.BASE], data[screen.choice()], 72136 + j)
        )
    csv_out("accuracy.csv", rows, OUTPUT)
    csv_out("paired.csv", changes, OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("run", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        prepare()
        os.environ.update(RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(score, product(cases.PANELS, screen.FORMATS, EXACT)))
        pin(META, signature())
    report()
