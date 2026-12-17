"""Compare masked contexts and four-byte corrections on six validation workloads."""

import argparse
import subprocess

import query_benchmark as earlier
from boundary_labels import OUT
from energy import digest, private_crate
from language_benchmark import capture
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

PILOT = (*REPRESENTATIVE, 12, 14)
MASKS = ("ahead", "behind", "case", "rim", "outer", "every")
BLOCKS = ("block_direct", "block_plain", "block_tag", "unroll8")
LIMITS = (64, 128, 256, 512)
SWITCH = tuple("limit" + str(k) for k in LIMITS)
BASE = (
    "fast",
    "balanced",
    "new_fast",
    "full_pair",
    "new_balanced",
    "residual",
    "direct",
)
OPS = (*BASE, *MASKS, *BLOCKS, *SWITCH)
DIR = OUT / "stencil"
NATIVE = OUT / "stencil-native"
GROUPS = (earlier.GROUP, *earlier.VALIDATE)
JOBS = tuple(
    (g, i)
    for g in ("syntax", "practical", "transfer", "challenge", "128000")
    for i in REPRESENTATIVE
)
paths = earlier.paths


def profiles(group):
    return tuple(i for i in PILOT if i in earlier.profiles(group))


def weights(i):
    name = PROFILES[i][0]
    return {
        key: digest(OUT / f"{key}-{name}.bin")
        for key in (
            "command-direct",
            "command-corrected",
            "six-delta",
            "technical-corrected",
            "technical-delta",
            "technical-only-delta",
            *("stencil-" + k for k in MASKS),
            "block-direct",
            "block-plain",
            "block-tag",
        )
    }


def timed(group):
    if group == "syntax":
        return (*OPS, "regular")
    keys = (*BASE[:5], "direct", "rim", "ahead", "behind", *BLOCKS[:3])
    if group in ("challenge", "128000"):
        return (*keys, "regular")
    return (*keys, *SWITCH, "regular")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        modules=("six", "fold", "stencil", "block"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    return native(True, folder=NATIVE, light=core, source="stencil_bench.rs")


def test():
    for cmd in (
        ["test", "--release", "-p", "tocolo-light", "--lib"],
        ["clippy", "--release", "--bin", "v2-benchmark", "--features", "parallel"],
        ["clippy", "--release", "-p", "tocolo-light", "--lib", "--tests"],
    ):
        if cmd[0] == "clippy":
            cmd.extend(["--", "-D", "warnings"])
        subprocess.run(["cargo", cmd[0], "--offline", *cmd[1:]], cwd=NATIVE, check=True)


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
            test()
        elif task == "validation":
            earlier.check_frozen()
            for group in GROUPS:
                capture(
                    exe, group, paths(group), OPS, weights, DIR, profiles(group), light
                )
        else:
            record(exe, JOBS, args.resume, weights, runfile, paths, timed)
