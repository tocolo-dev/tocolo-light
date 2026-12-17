"""Run the packed-table experiments on the four already evaluated preview suites."""

import argparse
import subprocess

import transfer_benchmark as old
from boundary_labels import OUT
from energy import digest, private_crate
from language_benchmark import capture
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

DIR = OUT / "fold"
NATIVE = OUT / "fold-native"
VALIDATE = ("transfer", *old.PREVIOUS)
JOBS = tuple(
    (g, i) for g in ("transfer", "challenge", "128000") for i in REPRESENTATIVE
)
CONTROLS = ("direct", "corrected", "fast", "balanced")
NEW = ("suffix", "suffix2048", "fold", "fold2048", "delta2048")
EQUIVALENT = ("group4", "group8", "group16", "group32")
OPS = (*CONTROLS, *NEW, *EQUIVALENT)
paths = old.paths


def weights(i):
    name = PROFILES[i][0]
    return {
        key: digest(OUT / f"{key}-{name}.bin")
        for key in (
            "command-direct",
            "command-corrected",
            "six-delta",
            "fold",
            "suffix",
        )
    }


def timed(group):
    if group == "transfer":
        return (*OPS, "regular", "sampled")
    if group == "challenge":
        return (*CONTROLS, "fold", "suffix", "group8", "regular", "sampled")
    return (*OPS, "regular", "sampled")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = private_crate(NATIVE, boundary=True, modules=("six", "fold"))
    return native(True, folder=NATIVE, light=core, source="fold_bench.rs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("test", "validation", "measure"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    exe = build()
    for action in args.actions:
        if action == "test":
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--offline",
                    "--release",
                    "-p",
                    "tocolo-light",
                    "--lib",
                ],
                cwd=NATIVE,
                check=True,
            )
        elif action == "measure":
            record(exe, JOBS, args.resume, weights, runfile, paths, timed)
        else:
            for group in VALIDATE:
                cases = tuple(i for g, i in old.JOBS if g == group)
                capture(
                    exe,
                    group,
                    paths(group),
                    OPS,
                    weights,
                    DIR,
                    profiles=cases,
                    route=light,
                )
