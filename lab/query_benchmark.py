"""Compare fixed-cost table fits and a short-text dictionary on held-out syntax."""

import argparse
import json
import subprocess

import command_benchmark
import practical_benchmark
import preview
import transfer_benchmark
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, private_crate
from language_benchmark import capture, check_inputs
from profiles import BASE, PROFILES, ROOT
from query_references import DIR, PINNED, SOURCE
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "query-native"
FROZEN = DIR / "frozen.json"
GROUP = "syntax"
VALIDATE = ("practical", "transfer", "challenge", "8192", "128000")
JOBS = tuple(
    (g, i)
    for g in (GROUP, "transfer", "practical", "challenge")
    for i in REPRESENTATIVE
)
CONTROLS = ("bytes4", "chars4", "fast", "balanced")
OPS = (
    *CONTROLS,
    "partial",
    "query_fast",
    "query_balanced",
    "previous_pieces",
    "query_pieces",
    "through160",
    "prose160",
)


def paths(group):
    if group == GROUP:
        return [DIR / "inputs.json"]
    if group == "practical":
        return practical_benchmark.paths(group)
    return transfer_benchmark.paths(group)


def profiles(group):
    return REPRESENTATIVE if group in ("8192", "128000") else EXACT


def weights(i):
    family = PROFILES[i][0]
    key = "expanded" if family in command_benchmark.NFC else "forward"
    files = [
        OUT / f"{k}-{family}.bin"
        for k in (
            "command-corrected",
            "six-delta",
            "query-corrected",
            "query-delta",
            "query-only-delta",
        )
    ] + [OUT / folder / f"{family}-{key}.bin" for folder in ("commands", "queries")]
    preview.verify(i)
    return {str(p.relative_to(OUT)): digest(p) for p in files}


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    if group == GROUP:
        return (*OPS, "regular")
    return (
        "fast",
        "balanced",
        "query_fast",
        "query_balanced",
        "through160",
        "prose160",
        "regular",
    )


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        modules=("six", "piece"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    return native(True, folder=NATIVE, light=core, source="query_bench.rs")


def info():
    check_inputs(SOURCE, PINNED)
    return {
        "reference": BASE,
        "data": PINNED,
        "inputs": digest(paths(GROUP)[0]),
        "checks": digest(DIR / "counts.json"),
        "methods": list(OPS),
        "files": {
            name: digest(ROOT / "lab" / name)
            for name in (
                "query_inputs.py",
                "query_fit.py",
                "query_test_inputs.py",
                "query_bench.rs",
                "query_benchmark.py",
                "query_report.py",
                "piece.rs",
                "preview.rs",
                "boundary.rs",
                "six.rs",
            )
        },
        "executable": digest(NATIVE / "target/release/v2-benchmark"),
        "tables": {PROFILES[i][0]: weights(i) for i in EXACT},
    }


def check_frozen():
    frozen = json.loads(FROZEN.read_bytes())
    assert info() == frozen
    return frozen


def run(task, resume):
    if task == "test":
        build()
        subprocess.run(
            [
                "cargo",
                "test",
                "--offline",
                "--release",
                "--features",
                "parallel",
                "--bin",
                "v2-benchmark",
            ],
            cwd=NATIVE,
            check=True,
        )
        return
    if task == "freeze":
        build()
        export(FROZEN, info(), False)
        return
    check_frozen()
    exe = NATIVE / "target/release/v2-benchmark"
    if task == "measure":
        record(exe, JOBS, resume, weights, runfile, paths, timed)
    else:
        for group in VALIDATE if task == "validation" else (GROUP,):
            capture(exe, group, paths(group), OPS, weights, DIR, profiles(group), light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("test", "freeze", "validation", "score", "measure")
    )
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        run(task, args.resume)
