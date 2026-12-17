"""Run the greedy controls separately from the corpus builder and tokenizer oracle."""

import argparse
import subprocess

from boundary_labels import OUT
from energy import digest
from four_benchmark import paths as earlier
from language_benchmark import capture
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, experiment_crate, light, record

DIR = OUT / "pieces"
NATIVE = OUT / "piece-native"
OLD = ("bytes4", "chars4", "fast", "balanced", "direct", "corrected", "overlap")
OPS = (
    *OLD,
    "forward",
    "reverse",
    "min",
    "median",
    "blend",
    "vote",
    "short32",
    "short64",
    "short128",
    "short256",
    "direct64",
    "median64",
)
VALIDATE = ("applications", "panel", "flores", "paragraphs", "development")
TIMED = (
    "direct",
    "corrected",
    "overlap",
    "forward",
    "reverse",
    "median",
    "short32",
    "short64",
    "short128",
    "short256",
    "direct64",
    "median64",
    "regular",
    "sampled",
)
JOBS = tuple((group, i) for group in ("applications", "panel") for i in REPRESENTATIVE)
TEST = tuple(("requests", i) for i in REPRESENTATIVE)


def paths(group):
    return [DIR / "inputs.json"] if group == "requests" else earlier(group)


def weights(i):
    family = PROFILES[i][0]
    return {
        path.name: digest(path)
        for path in [
            OUT / f"world-direct-{family}.bin",
            OUT / f"world-corrected-{family}.bin",
            DIR / f"{family}-forward.bin",
            DIR / f"{family}-reverse.bin",
        ]
    }


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    return native(
        True,
        folder=NATIVE,
        light=experiment_crate(NATIVE, modules=("piece",)),
        source="piece_bench.rs",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("test", "validation", "requests", "measure")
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
            record(
                exe, JOBS + TEST, args.resume, weights, runfile, paths, lambda g: TIMED
            )
        else:
            for group in VALIDATE if action == "validation" else ("requests",):
                capture(exe, group, paths(group), OPS, weights, DIR, route=light)
