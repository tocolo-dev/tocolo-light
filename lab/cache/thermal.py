"""Speed and error of compact layouts after an unrelated memory scan."""

import argparse
import json
import os
import random
import subprocess
from contextlib import contextmanager

import numpy as np
from accuracy import metrics
from build import digest
from cache_lab import GROUPS, HERE, LAB, OUT, PILOT, csv_out, json_out, worker
from isolated import SingleGate
from labels import EXACT, group_counts, inputs
from probe import call as slow
from probe import job

EXE = LAB / "thermal/target/release/climb"
FOLDER = LAB / "thermal-trials"
NAMES = (
    "old",
    "small",
    "main",
    "big",
    "avg",
    "step",
    "ascii",
    "short",
    "nibble",
    "nibbleavg",
    "k05",
    "k1",
    "k2",
    "k4",
    "bytes4",
)
TIMED = tuple(k for k in NAMES if k != "k4")
DEV = (
    [("short", g) for g in GROUPS]
    + [("repeat", "repeat_" + g) for g in ("commands", "mixed", "documents", "rust")]
    + [("contexts", "contexts")]
)


def build():
    def transform(path, src):
        if path == "src/v3/mod.rs":
            return (
                src
                + "\n#[allow(missing_docs)] pub mod thermal {\n"
                + (HERE / "thermal.rs").read_text()
                + "\n}\n"
            )
        if path == "src/v3/segmented.rs":
            return src.replace("fn spaces(", "pub(super) fn spaces(").replace(
                "fn load(", "pub(super) fn load("
            )
        return src

    worker("thermal", (HERE / "thermal_worker.rs").read_text(), transform)


@contextmanager
def serve(i, files):
    with subprocess.Popen(
        [EXE, str(i), LAB, "ranked", *files],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:

        def ask(k, op):
            p.stdin.write(f"{op} {k}\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline())

        try:
            yield int(p.stdout.readline()), ask
        finally:
            p.stdin.close()
            if p.wait(timeout=5):
                raise RuntimeError("worker failed")


def assess(ids):
    paths = [p for _, g in DEV for p in inputs(g)]
    target = FOLDER / "counts"
    target.mkdir(exist_ok=True, parents=True)
    rows = []
    for i in ids:
        truth = [group_counts(tag, i, g) for tag, g in DEV]
        edges = np.cumsum([0, *[len(t["y"]) for t in truth]])
        with serve(i, paths) as (n, ask):
            assert edges[-1] == n
            z = {k: np.asarray(ask(k, "counts")) for k in NAMES}
        # Cross-check the new implementation against the prior search implementation.
        jobs = [job("ranked", "4:p16+d20", i, b, 128) for b in (18, 19, 20, 0)]
        if i == 13:
            jobs = [
                (
                    *item[:3],
                    str(LAB / f"totals/ranked-{b}-50-2.bin") if b else "",
                    *item[4:],
                )
                for item, b in zip(jobs, (18, 19, 20, 0), strict=True)
            ]
        check = slow(paths, jobs)
        for k, old in zip(("small", "main", "big", "avg"), check, strict=True):
            np.testing.assert_array_equal(z[k], old, err_msg=k)
        np.savez(target / f"{i}.npz", **z, slices=edges)
        for j, (_, g) in enumerate(DEV):
            ref = truth[j]
            for k in NAMES:
                q = z[k][edges[j] : edges[j + 1]]
                original = {"old": "segmented"}.get(k, k)
                if original in ref:
                    np.testing.assert_array_equal(q, ref[original])
                a = metrics(ref["y"], q)
                rows.append({"profile": i, "method": k, "group": g, **a})
        print("verified", i, n, flush=True)
    csv_out("quality.csv", rows, FOLDER)


def run_trial(i, g, order):
    data = {}
    with serve(i, inputs(g)) as (n, ask):
        for k in order:
            data[k] = ask(k, 64)
        with np.load(FOLDER / f"counts/{i}.npz") as q:
            j = [name for _, name in DEV].index(g)
            a, b = q["slices"][j : j + 2]
            assert b - a == n
            for k in order:
                np.testing.assert_array_equal(ask(k, "counts"), q[k][a:b])
    return {"n": n, "times": data}


def measure(ids, groups, tag, trials):
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    rng = random.Random(27892)
    binary = digest(EXE)
    rows = []
    for i in ids:
        for g in groups:
            runs = []
            order = list(TIMED)
            for t in range(trials):
                rng.shuffle(order)
                file = FOLDER / f"{tag}/{i}-{g}-{t}.json"
                spec = {"i": i, "g": g, "order": order, "binary": binary}
                if not file.exists():
                    data = gate.run(lambda i=i, g=g, o=order: run_trial(i, g, o))
                    json_out(file, {"job": spec, **data})
                    print("accepted", i, g, t, flush=True)
                data = json.loads(file.read_bytes())
                assert spec == data["job"]
                runs.append(data)
            for k in TIMED:
                x = np.array([entry["times"][k] for entry in runs]) / runs[0]["n"]
                a, b, c = np.median(x, axis=0)
                rows.append(
                    {
                        "profile": i,
                        "group": g,
                        "method": k,
                        "first_ns": round(a, 2),
                        "second_ns": round(b, 2),
                        "third_ns": round(c, 2),
                    }
                )
    csv_out(f"{tag}-timing.csv", rows, FOLDER)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assess", "measure"))
    ap.add_argument("--ids", type=int, nargs="+")
    ap.add_argument("--groups", nargs="+", default=GROUPS)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--trials", type=int, default=7)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if a.op == "build":
        build()
    elif a.op == "assess":
        assess(a.ids or EXACT)
    else:
        measure(a.ids or PILOT, a.groups, a.tag, a.trials)
