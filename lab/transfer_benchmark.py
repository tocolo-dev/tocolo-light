"""Run the private Rust preview on an independent, previously unscored panel."""

import argparse
import subprocess

import app_peers
import command_benchmark as earlier
import preview
from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest, private_crate
from language_benchmark import capture, check_inputs
from profiles import PROFILES
from transfer_references import DIR, PINNED, SOURCE
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "transfer-native"
OPS = (
    "bytes4",
    "chars4",
    "v2fast",
    "v2balanced",
    "stride",
    "direct",
    "corrected",
    "fast",
    "balanced",
    "both",
    "deep",
    "short48",
)
PREVIOUS = ("challenge", "8192", "128000")
LIMITS = (128, 512, 2048)
JOBS = tuple(
    (g, i)
    for g in ("transfer", *PREVIOUS)
    for i in (EXACT if g in ("transfer", "challenge") else REPRESENTATIVE)
)


def paths(group):
    if group == "transfer":
        return [DIR / "inputs.json"]
    return earlier.paths(group)


def timed(group):
    if group == "transfer":
        return (*OPS, *(f"near{n}" for n in LIMITS), "regular", "sampled")
    if group == "challenge":
        return ("bytes4", "fast", "balanced", "regular", "sampled")
    return (
        "bytes4",
        "direct",
        "corrected",
        "fast",
        "balanced",
        "both",
        "regular",
        "sampled",
    )


def weights(i):
    h = preview.verify(i)
    family = PROFILES[i][0]
    mode = "expanded" if family in earlier.NFC else "forward"
    files = [
        OUT / f"{kind}-{family}.bin"
        for kind in ("command-direct", "six-deep", "world-stride")
    ]
    files.append(earlier.DIR / f"{family}-{mode}.bin")
    return {**h, **{str(p.relative_to(OUT)): digest(p) for p in files}}


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        stride=True,
        modules=("six", "piece"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    return native(True, folder=NATIVE, light=core, source="transfer_bench.rs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions",
        nargs="+",
        choices=("test", "previous", "transfer", "measure", "peers"),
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
        elif action == "peers":
            app_peers.measure("transfer", DIR, paths)
        else:
            for group in PREVIOUS if action == "previous" else ("transfer",):
                if group == "transfer":
                    check_inputs(SOURCE, PINNED)
                cases = tuple(i for g, i in JOBS if g == group)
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
