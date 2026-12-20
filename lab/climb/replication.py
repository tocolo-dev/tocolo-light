"""Offline independent repeat, run after recording replication.json."""

import argparse
import json
import os
import subprocess

import numpy as np
from accuracy import assignment
from alternatives import CRATE
from build import FIELD, HERE, OUT, put, verify_export
from labels import EXACT, FINAL, PILOT, group_counts, inputs, run
from measure import timed
from quiet import Gate

GROUPS = ["repeat_" + g for g in FINAL]
EXE = FIELD / "target/release/climb"
POLICIES = ["tier", "five", "six", "sel", "specialized", "bytes4", "chars4"]


def build():
    verify_export()
    put(CRATE / "src/bin/climb.rs", (HERE / "replication.rs").read_bytes())
    subprocess.run(
        [
            "cargo",
            "build",
            "--bin",
            "climb",
            "--locked",
            "--offline",
            "--release",
            "-j1",
            "--target-dir",
            FIELD / "target",
        ],
        cwd=CRATE,
        check=True,
    )


def labels():
    assert (HERE / "replication.json").read_bytes() == (
        OUT / "replication/manifest.json"
    ).read_bytes()
    run(
        GROUPS,
        EXACT,
        "repeat",
        independent=True,
        executable=EXE,
        policies=POLICIES,
        check_sample=False,
    )
    for g in GROUPS:
        lengths = np.array(
            [len(s.encode()) for p in inputs(g) for s in json.loads(p.read_bytes())]
        )
        for i in EXACT:
            d = group_counts("repeat", i, g)
            np.testing.assert_array_equal(
                d["tier"], np.where(lengths <= 128, d["six"], d["five"])
            )
    assignment("repeat")


def times():
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    jobs = [(g, i, ["regular", *POLICIES]) for i in PILOT for g in GROUPS]
    timed(gate, OUT / "trials/replication", jobs, executable=EXE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify", "time"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "verify": labels, "time": times}[parser.parse_args().mode]()
