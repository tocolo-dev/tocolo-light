"""Time bounded scans and vocabulary variants after adding short commands."""

import argparse
import subprocess

from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest
from language_benchmark import capture
from panel_references import model
from piece_benchmark import paths as previous
from profiles import PROFILES
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, experiment_crate, light, record

DIR = OUT / "commands"
NATIVE = OUT / "command-native"
NFC = ("qwen3", "qwen3.5", "minimax", "command-a")
OLD = ("bytes4", "chars4", "fast", "balanced", "corrected", "short64", "forward")
CUTOFFS = (32, 48, 64, 80, 96, 128)
OPS = (
    *OLD,
    "direct10",
    "corrected10",
    "overlap10",
    "cap512",
    "cap1024",
    "cap2048",
    "physical",
    "expanded",
    *(f"cut{n}" for n in CUTOFFS),
    "direct64",
    "select",
    "select_utf8",
)
VALIDATE = ("requests", "applications", "panel", "flores", "paragraphs", "development")
TRIALS = tuple((group, i) for group in ("requests", "128000") for i in REPRESENTATIVE)
TEST = tuple(("challenge", i) for i in EXACT)
MIX = (
    "corrected",
    "short64",
    "direct10",
    "corrected10",
    "overlap10",
    "cap512",
    "cap1024",
    "cap2048",
    "expanded",
    "cut32",
    "cut48",
    "cut64",
    "cut80",
    "cut96",
    "cut128",
    "direct64",
    "select",
    "select_utf8",
    "regular",
    "sampled",
)
LONG = (
    "corrected",
    "direct10",
    "corrected10",
    "cap512",
    "cap1024",
    "cap2048",
    "cut64",
    "regular",
    "sampled",
)
SHORT = (
    "bytes4",
    "chars4",
    "direct10",
    "corrected10",
    "cut48",
    "cut64",
    "cut96",
    "select",
    "regular",
    "sampled",
)


def timed(group):
    return {"requests": MIX, "128000": LONG, "challenge": SHORT}[group]


def paths(group):
    return [DIR / "inputs.json"] if group == "challenge" else previous(group)


def weights(i):
    family = PROFILES[i][0]
    tables = [
        OUT / f"world-corrected-{family}.bin",
        OUT / f"command-corrected-{family}.bin",
        OUT / f"command-direct-{family}.bin",
        OUT / f"pieces/{family}-forward.bin",
        DIR / f"{family}-forward.bin",
    ]
    if family in NFC:
        tables.append(DIR / f"{family}-expanded.bin")
    return {str(p.relative_to(OUT)): digest(p) for p in tables}


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    return native(
        True,
        folder=NATIVE,
        light=experiment_crate(NATIVE, modules=("piece",)),
        source="command_bench.rs",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions",
        nargs="+",
        choices=("test", "validation", "challenge", "measure", "time-test", "count"),
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--model", default=model(0))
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
                    "--release",
                    "--offline",
                    "-p",
                    "tocolo-light",
                    "--lib",
                ],
                cwd=NATIVE,
                check=True,
            )
        elif action == "count":
            slot = next(
                (i for i in EXACT if args.model in (*PROFILES[i][:2], model(i))), None
            )
            if slot is None:
                cli.error("Select a local family name or its representative model")
            weights(slot)
            raise SystemExit(subprocess.call([exe, light(slot), "--stdin"]))
        elif action in ("measure", "time-test"):
            record(
                exe,
                TRIALS if action == "measure" else TEST,
                args.resume,
                weights,
                runfile,
                paths,
                timed,
            )
        else:
            for group in VALIDATE if action == "validation" else ("challenge",):
                capture(exe, group, paths(group), OPS, weights, DIR, route=light)
