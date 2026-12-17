"""Freeze a numeric rule and a synthetic calibration update before confirmation."""

import argparse
import json
import subprocess

import field_benchmark as field
import lean_benchmark
import number_inputs
import numerals
import preview
import structure
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from confirm_references import DIR, PINNED, TEST
from energy import digest, put
from language_benchmark import capture, check_inputs
from machine_pins import SOURCE, pinned
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "confirm-native"
FROZEN = DIR / "frozen.json"
PARAMETERS = ROOT / "lab/machine_parameters.json"
GROUP = "confirm"
VALIDATE = (structure.GROUP, "numbers", field.GROUP, *field.VALIDATE)
JOBS = tuple((GROUP, i) for i in EXACT) + tuple(
    (g, i)
    for g in (
        structure.GROUP,
        field.GROUP,
        "syntax",
        "practical",
        "transfer",
        "challenge",
        "128000",
    )
    for i in REPRESENTATIVE
)
OPS = (
    "bytes4",
    "chars4",
    "routed_fast",
    "routed_balanced",
    "residual",
    "next_fast",
    "next_balanced",
    "full_pair",
    "limit96",
    "limit128",
    "blocks",
    "hybrid",
    "word",
    "mask",
)
CONTROL = ("new_fast", "new_balanced")


def paths(group):
    if group in (GROUP, structure.GROUP, "numbers"):
        d = {GROUP: DIR, structure.GROUP: structure.DIR, "numbers": number_inputs.DIR}
        return [d[group] / "inputs.json"]
    return field.paths(group)


def profiles(group):
    return (
        EXACT if group in (GROUP, structure.GROUP, "numbers") else field.profiles(group)
    )


def parameters(i):
    family = PROFILES[i][0]
    return {
        k: digest(OUT / f"{k}-{family}.bin")
        for k in (
            "machine-corrected",
            "machine-delta",
            "machine-only-delta",
            "machine-block",
        )
    }


def weights(i):
    previous = preview.verify(i, revised=True)
    result = parameters(i)
    assert result == json.loads(PARAMETERS.read_bytes())[PROFILES[i][0]]
    return {
        "technical-corrected": previous["corrected.bin"],
        "technical-delta": previous["extra.bin"],
        **result,
    }


def timed(group):
    if group == GROUP:
        return (*OPS, "regular", "sampled")
    return (
        "bytes4",
        "chars4",
        "routed_fast",
        "routed_balanced",
        "next_fast",
        "next_balanced",
        "limit96",
        "limit128",
        "blocks",
        "hybrid",
        "word",
        "mask",
        "regular",
        "sampled",
    )


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    numerals.install(core)
    target = core / "src/v2"
    block = lean_benchmark.choices((ROOT / "lab/block.rs").read_text())
    assert block.count("Run::candidate(b)") == 1
    block = block.replace("Run::candidate(b)", "super::numbers::candidate(b, family)")
    block = block.replace("Mode, Run, offset", "Mode, offset")
    put(target / "block.rs", block.encode())
    put(target / "block/select.rs", (ROOT / "lab/select.rs").read_bytes())
    put(target / "mod.rs", (target / "mod.rs").read_bytes() + b"\npub mod block;\n")
    return native(True, folder=NATIVE, light=core, source="confirm_bench.rs")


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


def snapshot():
    check_inputs(SOURCE, pinned(SOURCE))
    check_inputs(TEST, PINNED)
    control = field.check_frozen()
    files = (
        "confirm_inputs.py",
        "confirm_references.py",
        "confirm_benchmark.py",
        "confirm_bench.rs",
        "confirm_report.py",
        "packed.rs",
        "block.rs",
        "block_fit.py",
        "select.rs",
        "lean_benchmark.py",
        "machine_inputs.py",
        "machine_pins.py",
        "machine_fit.py",
        "numerals.py",
        "numbers.rs",
        "number_inputs.py",
        "number_benchmark.py",
        "preview.py",
        "preview.rs",
        "revised.rs",
        "stream.rs",
        "splice.rs",
        "fold.rs",
        "six.rs",
        "boundary.rs",
        "metered.rs",
        "field_report.py",
        "family_timing.py",
        "query_report.py",
        "practical_report.py",
        "language_report.py",
        "language_benchmark.py",
        "delta_fit.py",
        "language_fit.py",
    )
    return {
        "reference": BASE,
        "training": pinned(SOURCE),
        "data": PINNED,
        "inputs": {
            group: {p.name: digest(p) for p in paths(group)}
            for group in (*VALIDATE, GROUP)
        },
        "checks": digest(DIR / "counts.json"),
        "previous": control["executable"],
        "control": list(CONTROL),
        "methods": list(OPS),
        "files": {k: digest(ROOT / "lab" / k) for k in files},
        "executable": digest(NATIVE / "target/release/v2-benchmark"),
        "parameters": {PROFILES[i][0]: weights(i) for i in EXACT},
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


def run(task, resume, check):
    if task == "test":
        build()
        test()
        return
    if task == "parameters":
        export(PARAMETERS, {PROFILES[i][0]: parameters(i) for i in EXACT}, check)
        return
    if task == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    check_frozen()
    exe = NATIVE / "target/release/v2-benchmark"
    if task == "measure":
        record(exe, JOBS, resume, weights, runfile, paths, timed)
    else:
        if task == "score":
            capture(
                field.NATIVE / "target/release/v2-benchmark",
                GROUP,
                paths(GROUP),
                CONTROL,
                field.weights,
                DIR / "previous",
                EXACT,
                light,
            )
        for g in VALIDATE if task == "validation" else (GROUP,):
            capture(exe, g, paths(g), OPS, weights, DIR, profiles(g), light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=(
            "test",
            "parameters",
            "freeze",
            "validation",
            "score",
            "measure",
        ),
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        run(task, args.resume, args.check)
