"""Replay preflight decisions against exact raw token budgets, in isolation."""

import argparse
import json
import subprocess

import policy_benchmark as policy
from arch_checks import test_native
from boundary_labels import OUT
from boundary_report import export
from energy import digest
from profiles import ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, record

NATIVE = OUT / "budget-native"
EXE = NATIVE / "target/release/v2-benchmark"
DIR = OUT / "budget"
FROZEN = DIR / "frozen.json"
BASE = ("bytes4", "chars4", "next_fast", "selective", "next_balanced")
# First item is also the cutoff for measured CPU and time. All cutoffs
# and windows are validation scenarios. They do not tune an estimator.
LIMITS = {
    "confirm": (128, 512, 2048),
    "everyday": (512, 128, 2048),
    "documents": (8192, 2048, 32768),
    "longform": (8192, 4096, 16384),
}
WIDTHS = (0, 5, 10, 20)
JOBS = tuple((g, i) for g in LIMITS for i in REPRESENTATIVE)
paths = policy.paths


def timed(group):
    cutoff = LIMITS[group][0]
    return (*BASE, *(f"{k}_{cutoff}" for k in BASE), "regular")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    policy.check_frozen()
    # Depend on the already frozen source copy, never modify that crate.
    native(True, folder=NATIVE, light=policy.NATIVE / "light", source="budget_bench.rs")
    test_native(NATIVE)
    subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
        ],
        cwd=NATIVE,
        check=True,
    )


def snapshot():
    original = policy.check_frozen()
    sources = (
        "budget_bench.rs",
        "budget_benchmark.py",
        "budget_report.py",
        "latency.rs",
        "latency.py",
        "metered.rs",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": original["reference"],
        "controls": digest(policy.FROZEN),
        "parameters": original["parameters"],
        "inputs": {g: original["inputs"][g] for g in LIMITS},
        "executable": digest(EXE),
        "sources": {k: digest(ROOT / "lab" / k) for k in sources},
        "cutoffs": {g: list(v) for g, v in LIMITS.items()},
        "exact_band_pct": list(WIDTHS),
        "methods": list(BASE),
        "timed_band_pct": 10,
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


def run(stage, check, resume):
    if stage == "test":
        build()
    elif stage == "freeze":
        export(FROZEN, snapshot(), check)
    else:
        check_frozen()
        record(EXE, JOBS, resume, policy.weights, runfile, paths, timed)
        check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stages", nargs="+", choices=("test", "freeze", "measure"))
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.stages:
        run(stage, args.check, args.resume)
