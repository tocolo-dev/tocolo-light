"""Compare summaries, single-pass counting, summing and prefix reuse."""

import argparse
import subprocess

import preview
from boundary_labels import OUT
from energy import digest
from language_benchmark import capture
from splice_inputs import CASES, DIR
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "splice-native"
OPS = (
    "bytes4",
    "sum_fast",
    "sum_balanced",
    "sum_live",
    "fast",
    "balanced",
    "stream",
    "reuse_fast",
    "reuse_balanced",
    "live_fast",
    "live_balanced",
    "insert_fast",
    "insert_balanced",
    "build_insert_fast",
    "build_insert_balanced",
    "build_fast",
    "build_balanced",
)
JOBS = tuple((group, i) for group in CASES for i in REPRESENTATIVE)


def weights(i):
    return preview.verify(i, revised=True)


def paths(group):
    return [DIR / f"{group}.json"]


def timed(group):
    return (*OPS, "regular")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    return native(True, folder=NATIVE, light=core, source="splice_bench.rs")


def test():
    for cmd in (
        ["test", "--release", "-p", "tocolo-light", "--lib"],
        [
            "clippy",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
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
        subprocess.run(["cargo", cmd[0], "--offline", *cmd[1:]], cwd=NATIVE, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "validation", "measure"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    exe = build()
    for task in args.tasks:
        if task == "test":
            test()
        elif task == "validation":
            for group in CASES:
                capture(
                    exe, group, paths(group), OPS, weights, DIR, REPRESENTATIVE, light
                )
            (DIR / "validation.sha256").write_text(digest(exe) + "\n")
        else:
            assert (DIR / "validation.sha256").read_text().strip() == digest(exe)
            record(exe, JOBS, args.resume, weights, runfile, paths, timed)
