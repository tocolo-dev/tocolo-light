"""Identical predictions under different address ranges in the real estimator."""

import argparse
import json
import os
import subprocess

import numpy as np
from build import digest
from cache_lab import GROUPS, HERE, LAB, OUT, PILOT, csv_out, json_out, worker
from isolated import SingleGate
from labels import inputs
from thermal import FOLDER

EXE = LAB / "spread/target/release/climb"
DEST = LAB / "spread-trials"


def build():
    # The runtime shift is identical in every trial. One non-inlined timer
    # drives the same scoring loop. No allocations or loading inside the timer.
    source = (HERE / "thermal.rs").read_text()
    changes = [
        ("scores: &'a [u8; SLOTS],", "scores: &'a [u8], addr_shift:u32,"),
        ("scores: scores.try_into().unwrap(),", "scores,addr_shift:44,"),
        (" >> 44) as usize;", " >> self.addr_shift) as usize;"),
        (
            "pub fn new(",
            """pub fn layout(&mut self,b:&'a [u8],shift:u32) {
            self.scores=b; self.addr_shift=shift;
        }
        pub fn new(""",
        ),
    ]
    for a, b in changes:
        assert source.count(a) == 1, a
        source = source.replace(a, b)

    def transform(path, src):
        if path == "src/v3/mod.rs":
            return (
                src + "\n#[allow(missing_docs)] pub mod thermal {\n" + source + "\n}\n"
            )
        if path == "src/v3/segmented.rs":
            return src.replace("fn spaces(", "pub(super) fn spaces(").replace(
                "fn load(", "pub(super) fn load("
            )
        return src

    worker("spread", (HERE / "spread.rs").read_text(), transform)


def run(i, g, t):
    file = inputs(g)[0]
    rows, counts = json.loads(subprocess.check_output([EXE, LAB, str(i), str(t), file]))
    with np.load(FOLDER / f"counts/{i}.npz") as ref:
        j = GROUPS.index(g)
        a, b = ref["slices"][j : j + 2]
        np.testing.assert_array_equal(counts, ref["main"][a:b])
    return {"rows": rows, "n": len(counts)}


def measure():
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    binary = digest(EXE)
    summary = []
    for g in GROUPS:
        for i in PILOT:
            tables = []
            for t in (0, 2, 4):
                file = DEST / f"{g}-{i}-{t}.json"
                job = {
                    "i": i,
                    "g": g,
                    "t": t,
                    "binary": binary,
                    "input": digest(inputs(g)[0]),
                }
                if not file.exists():
                    entry = gate.run(lambda i=i, g=g, t=t: run(i, g, t))
                    json_out(file, {"job": job, **entry})
                    print("accepted", g, i, t, flush=True)
                data = json.loads(file.read_bytes())
                assert data["job"] == job
                a = np.array(data["rows"])
                assert a.shape == (98, 5)
                tables.append(
                    np.stack(
                        [
                            np.median(a[a[:, 1] == b, 2:], axis=0) / data["n"]
                            for b in (1, 2, 4, 8, 16, 32, 0)
                        ]
                    )
                )
            alltimes = np.stack(tables)
            mid = np.median(alltimes, axis=0)
            for j, width in enumerate((1, 2, 4, 8, 16, 32, "padded32")):
                first, second, third = mid[j]
                summary.append(
                    {
                        "profile": i,
                        "group": g,
                        "layout": width,
                        "first_ns": round(first, 3),
                        "second_ns": round(second, 3),
                        "third_ns": round(third, 3),
                        "first_vs_1m": round(first / mid[0, 0], 5),
                        "min_first": round(alltimes[:, j, 0].min(), 3),
                        "max_first": round(alltimes[:, j, 0].max(), 3),
                    }
                )
    csv_out("spread.csv", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "measure"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "measure": measure}[ap.parse_args().op]()
