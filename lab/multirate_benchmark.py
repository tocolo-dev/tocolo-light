"""Compare sampling geometries with the frozen candidate on long text."""

import argparse
import json

import document_benchmark as documents
import machine_preview
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from profiles import BASE, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "multirate-native"
DIR = OUT / "multirate"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
GROUPS = ("documents", "8192", "128000")
JOBS = tuple((g, i) for g in GROUPS for i in REPRESENTATIVE)
OPS = (
    "next_fast",
    "fast4",
    "next_balanced",
    "bal2",
    "bal4",
    "bal8",
    "bal16",
    "width16",
    "width32",
    "width128",
    "tri2_half",
    "tri4_half",
    "tri4_quarter",
    "tri8_quarter",
    "pair2_half",
    "pair4_half",
    "pair4_quarter",
    "pair8_quarter",
    "full_fast",
    "full_balanced",
)
paths = documents.paths


def profiles(g):
    return EXACT if g == "documents" else REPRESENTATIVE


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    assert group in GROUPS
    return (*OPS, "regular")


def build():
    core = machine_preview.assemble(NATIVE)
    fold = core / "src/v2/fold.rs"
    put(fold, fold.read_bytes() + b"\nmod multirate;\n")
    put(fold.parent / "fold/multirate.rs", (ROOT / "lab/multirate.rs").read_bytes())
    return native(True, folder=NATIVE, light=core, source="multirate_bench.rs")


def snapshot():
    d = documents.check_frozen()
    sources = (
        "multirate.rs",
        "multirate_bench.rs",
        "multirate_benchmark.py",
        "multirate_report.py",
        "arch_checks.py",
        "machine_preview.py",
        "fold.rs",
        "family_timing.py",
    )
    return {
        "reference": BASE,
        "data": {g: {p.name: digest(p) for p in paths(g)} for g in GROUPS},
        "controls": [d["executable"], d["previous"]],
        "sources": {s: digest(ROOT / "lab" / s) for s in sources},
        "parameters": d["parameters"],
        "ops": list(OPS),
        "executable": digest(EXE),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "freeze", "score", "measure"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.tasks:
        if stage == "test":
            build()
            test_native(NATIVE)
            continue
        if stage == "freeze":
            if not args.check:
                build()
            export(FROZEN, snapshot(), args.check)
            continue
        check_frozen()
        if stage == "score":
            for g in GROUPS:
                capture(
                    EXE,
                    g,
                    paths(g),
                    OPS,
                    machine_preview.verify,
                    DIR,
                    profiles(g),
                    light,
                )
        else:
            record(
                EXE, JOBS, args.resume, machine_preview.verify, runfile, paths, timed
            )
        check_frozen()
