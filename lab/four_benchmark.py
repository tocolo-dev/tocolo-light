"""Check whether a full four-byte stride beats skipping one byte in four."""

import argparse
import subprocess

from boundary_labels import OUT
from energy import digest
from language_benchmark import capture
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, experiment_crate, light, record
from world_benchmark import paths as prior_files

DIR = OUT / "four"
NATIVE = OUT / "four-native"
TABLES = (
    "four-high",
    "four-middle",
    "four-mini",
    "four-patch",
    "world-stride",
    "world-direct",
    "world-corrected",
)
OLD = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "stride_768",
    "stride",
    "thin4",
    "direct_1024",
    "direct",
    "corrected_1024",
    "corrected",
    "overlap",
)
NEW = tuple(
    k + size
    for k in ("high", "middle", "mini", "patch")
    for size in ("_512", "_1024", "")
)
OPS = OLD + NEW
VALIDATE = ("development", "panel", "flores", "paragraphs")
TIMED = ("stride_768", "thin4", "direct_1024", "corrected", *NEW)
APP = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "stride_768",
    "stride",
    "thin4",
    "direct_1024",
    "direct",
    "corrected_1024",
    "corrected",
    "overlap",
    "high",
    "middle",
    "mini",
    "patch",
    "regular",
    "sampled",
)
JOBS = tuple((g, i) for g in ("panel", "128000") for i in REPRESENTATIVE)
TRIALS = tuple(("applications", i) for i in (*REPRESENTATIVE, 15))


def paths(group):
    if group == "applications":
        return [DIR / "inputs.json"]
    return prior_files(group)


def build():
    light_crate = experiment_crate(NATIVE, modules=("four",))
    return native(True, folder=NATIVE, light=light_crate, source="four_bench.rs")


def weights(i):
    return {k: digest(OUT / f"{k}-{PROFILES[i][0]}.bin") for k in TABLES}


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    return APP if group == "applications" else TIMED


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("test", "validation", "applications", "measure")
    )
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    exe = build()
    for action in args.actions:
        if action == "test":
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "-p",
                    "tocolo-light",
                    "--lib",
                    "--release",
                    "--offline",
                ],
                check=True,
                cwd=NATIVE,
            )
        elif action == "measure":
            record(exe, JOBS + TRIALS, args.resume, weights, runfile, paths, timed)
        else:
            for group in VALIDATE if action == "validation" else ("applications",):
                capture(exe, group, paths(group), OPS, weights, DIR, route=light)
