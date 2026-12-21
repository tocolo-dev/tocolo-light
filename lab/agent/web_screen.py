"""Check weight changes and stratified sample layouts on previously labeled agents."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import sampling_probe as base
import web_fit as fit
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT

WORK = fit.WORK / "screen"
OUTPUT = REPORT / "web_fit"
CODE = WORK / "phase.rs"
EXE = WORK / "phase"
SCHEDULES = ("current", "w16", "b768", "w16_plus", "b1024", "w16_double")
RULES = ("hash", "mirror", "golden", "reverse", "shuffle", "center")
GRID = [f"{s}_{r}" for s in SCHEDULES for r in RULES]
METHODS = [*base.METHODS, *GRID]
COLLECTIONS = {"coding": ("coding",), "short": ("short",), "search": ("web", "web2")}


def build():
    src = change(base.SRC.read_text(), "table.score(text)", "table.grid(text)")
    put(CODE, (src + (HERE / "phase_probe.rs").read_text()).encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )


def array(k, p, f):
    return WORK / f"{k}-{p}-{f}.npy"


def execute(i, k, paths, n):
    result = subprocess.check_output([EXE, fit.pack(k, i), *paths])
    return np.frombuffer(result, dtype="<i8").reshape(n, len(METHODS))


def predict(jobs):
    build()
    assert fit.meta() == read(fit.PINS)
    base.summarize()
    paths = [base.path(*k) for k in base.KEYS]
    sizes = [base.targets(*k).shape[1] for k in base.KEYS]
    edges = np.cumsum([0, *sizes])
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for key in fit.KEYS:
            task = partial(execute, k=key, paths=paths, n=sum(sizes))
            outputs = np.stack(list(pool.map(task, EXACT)))
            for method in SCHEDULES[:-1]:
                np.testing.assert_array_equal(
                    outputs[:, :, METHODS.index(method + "_hash")],
                    outputs[:, :, METHODS.index(method)],
                )
            for j, (p, f) in enumerate(base.KEYS):
                vals = outputs[:, edges[j] : edges[j + 1]]
                if key in ("web000", "web400"):
                    old = "w0-b1" if key == "web000" else "w4-b1"
                    np.testing.assert_array_equal(
                        vals[:, :, : len(base.METHODS)],
                        np.load(base.WORK / f"{p}-{f}-{old}.npy"),
                    )
                np.save(array(key, p, f), vals)
            print("scored", key, outputs.shape, flush=True)


def moments(y, x):
    d = (x - y).ravel()
    n = (len(d) + 99) // 100
    return {
        **base.metrics(y, x),
        "under_tail": round(np.partition(np.maximum(-d, 0), -n)[-n:].mean(), 6),
        "over_tail": round(np.partition(np.maximum(d, 0), -n)[-n:].mean(), 6),
        "max_family": round(
            float((100 * abs(x - y).sum(axis=1) / y.sum(axis=1)).max()), 6
        ),
        "under_risk": int(((20 * d < -y.ravel()) & (d <= -512)).sum()),
    }


def report():
    pin(
        WORK / "outputs.json",
        {
            "probe": digest(CODE),
            "training": digest(fit.PINS),
            "design": digest(base.WORK / "inputs.json"),
            "columns": METHODS,
            "results": {path.name: digest(path) for path in sorted(WORK.glob("*.npy"))},
        },
    )
    results = []
    for group, panels in COLLECTIONS.items():
        parts = [(p, f) for p, f in base.KEYS if p in panels]
        y = np.concatenate([base.targets(*k) for k in parts], axis=1)
        for key in fit.KEYS:
            x = np.concatenate([np.load(array(key, *k)) for k in parts], axis=1)
            for j, m in enumerate(METHODS):
                if m.endswith("_hash") and m[:-5] in base.METHODS:
                    continue
                v = x[:, :, j]
                results.append(
                    {"group": group, "pack": key, "layout": m, **moments(y, v)}
                )
    csv_out("development.csv", results, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if args.op == "run":
        predict(args.jobs)
    report()
