"""Freeze the nested sampler and verify it on familiar data before LongBench."""

import argparse
import json
import subprocess

import confirm_benchmark as previous
import machine_preview
import numerals
import preview
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from document_references import DIR, PINNED, SOURCE
from energy import digest, put
from language_benchmark import capture, check_inputs
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "document-native"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
GROUP = "documents"
VALIDATE = ("field", "transfer", "8192", "128000")
JOBS = tuple((GROUP, i) for i in EXACT)
METHODS = (
    "bytes4",
    "chars4",
    "v2fast",
    "v2balanced",
    "fixed512",
    "fixed1024",
    "next_fast",
    "fixed4096",
    "fixed8192",
    "next_balanced",
    "stop2",
    "stop3",
    "stop4",
)
OPS = (*METHODS, "budget2", "budget3", "budget4")


def paths(group):
    if group == GROUP:
        return [DIR / "inputs.json"]
    return previous.paths(group)


def timed(group):
    assert group == GROUP
    return (*METHODS, "regular", "sampled")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    numerals.install(core)
    target = core / "src/v2/boundary.rs"
    put(target, target.read_bytes() + b"\nmod progressive;\n")
    put(
        target.parent / "boundary/progressive.rs",
        (ROOT / "lab/progressive.rs").read_bytes(),
    )
    return native(True, folder=NATIVE, light=core, source="document_bench.rs")


def test():
    for args in (
        ("test", "--release", "-p", "tocolo-light", "--lib"),
        (
            "clippy",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--tests",
            "--",
            "-D",
            "warnings",
        ),
        (
            "clippy",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
            "--",
            "-D",
            "warnings",
        ),
        (
            "check",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--target",
            "wasm32-unknown-unknown",
        ),
    ):
        subprocess.run(
            ["cargo", args[0], "--locked", "--offline", *args[1:]],
            cwd=NATIVE,
            check=True,
        )


def snapshot():
    check_inputs(SOURCE, PINNED)
    prior = previous.check_frozen()
    files = (
        "document_inputs.py",
        "document_benchmark.py",
        "document_references.py",
        "document_report.py",
        "document_bench.rs",
        "progressive.rs",
        "machine_preview.py",
        "kimi_bridge.py",
        "transfer_report.py",
        "energy.py",
        "world_benchmark.py",
        "world_report.py",
    )
    return {
        "reference": BASE,
        "data": PINNED,
        "inputs": {
            group: {p.name: digest(p) for p in paths(group)}
            for group in (*VALIDATE, GROUP)
        },
        "checks": digest(DIR / "counts.json"),
        "previous": prior["executable"],
        "previous_sources": prior["files"],
        "previous_parameters": prior["parameters"],
        "methods": list(OPS),
        "files": {k: digest(ROOT / "lab" / k) for k in files},
        "executable": digest(EXE),
        "parameters": {PROFILES[i][0]: machine_preview.verify(i) for i in EXACT},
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
    if task == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    check_frozen()
    if task == "measure":
        record(EXE, JOBS, resume, machine_preview.verify, runfile, paths, timed)
    else:
        for g in VALIDATE if task == "validation" else (GROUP,):
            profiles = REPRESENTATIVE if g != GROUP else EXACT
            capture(EXE, g, paths(g), OPS, machine_preview.verify, DIR, profiles, light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("test", "freeze", "validation", "score", "measure")
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        run(task, args.resume, args.check)
