"""Compare five six-byte corrections on previously measured inputs."""

import argparse
import subprocess

import command_benchmark as earlier
from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest
from language_benchmark import capture
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, experiment_crate, light, record

DIR = OUT / "six"
NATIVE = OUT / "six-native"
VALIDATE = ("challenge", *earlier.VALIDATE)
TRIALS = tuple(
    (group, i) for group in ("challenge", "requests", "128000") for i in REPRESENTATIVE
)
OLD = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "direct10",
    "corrected10",
    "overlap10",
    "expanded",
    "cut48",
)
OPS = (
    *OLD,
    "plain",
    "tag",
    "deep",
    "delta",
    "trio",
    "trio1536",
    "plain_both",
    "tag_both",
    "deep_both",
    "delta_both",
    "tag48",
    "deep48",
    "deep2048",
)


def timed(group):
    if group == "128000":
        return (
            "direct10",
            "corrected10",
            "plain",
            "tag",
            "deep",
            "delta",
            "trio",
            "trio1536",
            "deep2048",
            "regular",
            "sampled",
        )
    return (*OPS[4:7], *OPS[8:-1], "regular", "sampled")


paths = earlier.paths


def weights(i):
    name = PROFILES[i][0]
    mode = "expanded" if name in earlier.NFC else "forward"
    files = [
        OUT / f"{kind}-{name}.bin"
        for kind in (
            "command-direct",
            "command-corrected",
            "six-plain",
            "six-tag",
            "six-deep",
            "six-delta",
            "six-trio",
        )
    ]
    files.append(earlier.DIR / f"{name}-{mode}.bin")
    return {str(p.relative_to(OUT)): digest(p) for p in files}


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    return native(
        True,
        folder=NATIVE,
        light=experiment_crate(NATIVE, modules=("piece", "six")),
        source="six_bench.rs",
    )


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
            record(exe, TRIALS, args.resume, weights, runfile, earlier.paths, timed)
        else:
            for g in VALIDATE:
                capture(
                    exe,
                    g,
                    earlier.paths(g),
                    OPS,
                    weights,
                    DIR,
                    profiles=EXACT,
                    route=light,
                )
            capture(
                exe,
                "128000",
                paths("128000"),
                OPS,
                weights,
                DIR,
                profiles=REPRESENTATIVE,
                route=light,
            )
