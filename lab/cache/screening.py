"""End-to-end exact checks with a 10% early discard margin. No fitting."""

import argparse
import os
import subprocess

import numpy as np
import stand
from application import sweeps
from build import put
from cache_lab import HERE, PILOT, csv_out
from labels import EXACT, PROFILES
from stand_run import STUDY

EXE = stand.CRATE / "target/release/replay"
METHODS = ("regular", "bytes4", "segmented", "compact", "plain48", "plain128")
BUDGETS = {
    "questions": (32,),
    "requests": (128,),
    "chunks": (256, 512),
    "passages": (256, 512),
    "code": (2048, 4096),
    "dialogues": (2048,),
}
PAIRS = [(g, b) for g, limits in BUDGETS.items() for b in limits]
CHECKS = ("count", "fits")


def build():
    common = (HERE / "compare.rs").read_text()
    protocol = common[common.index("type Op") : common.index("fn main()")]
    text = (HERE / "filter.rs").read_text()
    assert text.count("// WORKER") == 1
    put(stand.CRATE / "src/bin/replay.rs", text.replace("// WORKER", protocol).encode())
    for op in ("build", "clippy"):
        flags = ["--", "-D", "warnings"] if op == "clippy" else []
        subprocess.run(
            [
                "cargo",
                op,
                "-j1",
                "--bin",
                "replay",
                "--release",
                "--locked",
                "--offline",
                *flags,
            ],
            cwd=stand.CRATE,
            check=True,
        )


def answers(i, g, b):
    data = STUDY.answers(i, g)
    y = data["y"]
    assert (y > 0).all()
    regular = 1 + np.where(y <= b, y, 0)
    result = {"y": y, "regular": regular}
    for k in METHODS[1:]:
        result[k] = np.where(10 * data[k] > 11 * b, 0, regular)
        assert np.all((result[k] <= 1) | (result[k] == regular))
    return result


def decisions():
    rows = []
    for g, b in PAIRS:
        for i in EXACT:
            data = answers(i, g, b)
            fit = data["y"] <= b
            for k in METHODS:
                skipped = data[k] == 0
                rows.append(
                    {
                        "group": g,
                        "cap": b,
                        "profile": i,
                        "family": PROFILES[i][0],
                        "method": k,
                        "n": len(fit),
                        "fits": int(fit.sum()),
                        "skipped": int(skipped.sum()),
                        "lost_fits": int((fit & skipped).sum()),
                        "wrongly_admitted": int((~fit & (data[k] > 1)).sum()),
                        "max_spare_lost": int(
                            (b - data["y"][fit & skipped]).max(initial=0)
                        ),
                    }
                )
    csv_out("filter.csv", rows)


def prepare(group, profile, cap, check):
    os.environ["LIGHT_FILTER_CHECK"] = check
    os.environ["LIGHT_FILTER_CAP"] = str(cap)
    expected = answers(profile, group, cap)
    if check == "fits":
        # Exact decisions are independently checked against the count oracle.
        for k in METHODS:
            expected[k] = np.minimum(expected[k], 2)
    return expected


def run(measure):
    cases = [
        {"check": task, "group": g, "cap": b, "profile": i}
        for g, b in PAIRS
        for i in PILOT
        for task in CHECKS
    ]
    sweeps("filter", EXE, METHODS, cases, prepare, measure)
    decisions()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "measure", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    arg = p.parse_args().op
    if arg == "build":
        build()
    else:
        run(arg == "measure")
