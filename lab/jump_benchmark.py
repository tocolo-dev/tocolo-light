"""Test prefix parallelism and bounded greedy sampling on existing validation sets."""

import argparse
import subprocess

import query_benchmark as original
from boundary_labels import OUT
from energy import private_crate
from language_benchmark import capture
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "jump-native"
DIR = OUT / "jump"
GROUPS = (original.GROUP, *original.VALIDATE)
JOBS = tuple(
    (g, i)
    for g in ("syntax", "practical", "transfer", "challenge", "128000")
    for i in REPRESENTATIVE
)
CONTROLS = ("query_fast", "query_balanced", "query_pieces", "through160", "partial")
MIDDLE = ("middle", "restore", "word48", "word96", "word160")
CAPS = (128, 256, 512, 1024, 2048, 4096)
SAMPLES = tuple(f"sample{n}" for n in CAPS)
OPS = (*CONTROLS, "jump", "tagged", "jump160", "jump_fast", *SAMPLES, *MIDDLE)
paths = original.paths
profiles = original.profiles


def weights(i):
    return {
        name: key
        for name, key in original.weights(i).items()
        if name.startswith(
            (
                "queries/",
                "query-corrected-",
                "query-delta-",
                "command-corrected-",
                "query-only-delta-",
            )
        )
    }


def timed(group):
    if group == "challenge":
        return (*CONTROLS, "jump", "tagged", "jump160", "jump_fast", *MIDDLE, "regular")
    if group == "128000":
        return (
            "query_fast",
            "query_balanced",
            "query_pieces",
            "jump",
            "tagged",
            "middle",
            "restore",
            *SAMPLES,
            "regular",
        )
    if group == "practical":
        return (*CONTROLS, "jump", "jump160", *MIDDLE, "regular")
    return (*OPS, "regular")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        modules=("six", "piece", "fold", "middle"),
        extensions=(
            ("boundary", "stream"),
            ("piece", "jump"),
            ("piece", "window_pieces"),
        ),
        exposed=(("boundary", "stream"), ("piece", "jump")),
    )
    return native(True, folder=NATIVE, light=core, source="jump_bench.rs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "validation", "measure"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    exe = build()
    for task in args.tasks:
        if task == "test":
            for cmd in (
                ["test", "--release", "-p", "tocolo-light", "--lib"],
                [
                    "clippy",
                    "--release",
                    "--bin",
                    "v2-benchmark",
                    "--features",
                    "parallel",
                    "--",
                    "-D",
                    "warnings",
                ],
                [
                    "clippy",
                    "--release",
                    "-p",
                    "tocolo-light",
                    "--lib",
                    "--tests",
                    "--",
                    "-D",
                    "warnings",
                ],
            ):
                subprocess.run(
                    ["cargo", cmd[0], "--offline", *cmd[1:]], cwd=NATIVE, check=True
                )
        elif task == "validation":
            original.check_frozen()
            for group in GROUPS:
                capture(
                    exe, group, paths(group), OPS, weights, DIR, profiles(group), light
                )
        else:
            record(exe, JOBS, args.resume, weights, runfile, paths, timed)
