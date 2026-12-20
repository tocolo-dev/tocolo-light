"""Shared shuffled, guarded 64 MiB pressure trials for the development workers."""

import json
import os
import random
import subprocess
from contextlib import contextmanager
from functools import partial

import numpy as np
from build import digest
from cache_lab import LAB, OUT, csv_out, json_out
from isolated import SingleGate
from labels import inputs
from thermal import DEV

IDS = (0, 8)


@contextmanager
def serve(i, files, exe):
    with subprocess.Popen(
        [exe, str(i), LAB, *files],
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:

        def cmd(action, key):
            child.stdin.write(f"{action} {key}\n")
            child.stdin.flush()
            return np.array(json.loads(child.stdout.readline()), np.int64)

        try:
            yield int(child.stdout.readline()), cmd
        finally:
            child.stdin.close()
            if child.wait(timeout=10):
                raise RuntimeError("trial worker failed")


def once(i, g, order, exe, archive, identical):
    j = [name for _, name in DEV].index(g)
    with np.load(archive) as ref, serve(i, inputs(g), exe) as (n, cmd):
        a, b = ref["slices"][j : j + 2]
        assert b - a == n
        times = {k: cmd(64, k).tolist() for k in order}
        for k in order:
            expected = ref["compact" if k in identical else k]
            np.testing.assert_array_equal(cmd("counts", k), expected[a:b], err_msg=k)
    return {"times": times, "n": n}


def measure(folder, plan, seed, *, identical=(), legacy=False):
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    exe = folder / "target/release/climb"
    fp = digest(exe)
    rng = random.Random(seed)
    rows = []
    # Keep the first thinning experiment's filenames and trial metadata
    # compatible with the observer logs produced before the later screens.
    cache, field, prefix, outfile = (
        ("timing", "trial", "trial-", "speed.csv")
        if legacy
        else ("times", "index", "", "timing.csv")
    )
    for i in IDS:
        archive = folder / f"{prefix}{i}.npz"
        for g, methods in plan.items():
            order = list(methods)
            trials = []
            for t in range(7):
                rng.shuffle(order)
                path = folder / cache / f"{i}-{g}-{t}.json"
                job = {"profile": i, "group": g, field: t, "order": order, "binary": fp}
                if not path.exists():
                    value = gate.run(
                        partial(once, i, g, order, exe, archive, identical)
                    )
                    json_out(path, {"job": job, **value})
                    print("accepted", i, g, t, flush=True)
                row = json.loads(path.read_bytes())
                assert job == row["job"] and set(row["times"]) == set(methods)
                trials.append(row)
            for k in sorted(methods) if identical else methods:
                a, b, c = (
                    np.median([r["times"][k] for r in trials], axis=0) / trials[0]["n"]
                )
                rows.append(
                    {
                        "profile": i,
                        "group": g,
                        "method": k,
                        "first_ns": round(a, 3),
                        "second_ns": round(b, 3),
                        "third_ns": round(c, 3),
                    }
                )
    csv_out(outfile, rows, folder)
