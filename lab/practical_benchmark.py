"""Freeze the old and new executable, then score the unseen technical text."""

import argparse
import json

import fold_benchmark as packed
import transfer_benchmark as prior
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from language_benchmark import capture, check_inputs
from practical_references import DIR, PINNED, SOURCE
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

ENGINES = (("prior", prior), ("packed", packed))
GROUP = "practical"
FROZEN = DIR / "frozen.json"
OPS = (*prior.OPS, *packed.NEW)
JOBS = tuple((GROUP, i) for i in REPRESENTATIVE)
NATIVE = packed.NATIVE


def paths(group):
    assert group == GROUP
    return [DIR / "inputs.json"]


def timed(group):
    assert group == GROUP
    return (*packed.CONTROLS, *packed.NEW, "regular", "sampled")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def weights(i):
    return {name: suite.weights(i) for name, suite in ENGINES}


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
                "fold.rs",
                "fold_fit.py",
                "six.rs",
                "boundary.rs",
                "preview.rs",
                "fold_bench.rs",
                "transfer_bench.rs",
            )
        },
        "executables": {
            name: digest(suite.NATIVE / "target/release/v2-benchmark")
            for name, suite in ENGINES
        },
        "tables": {PROFILES[i][0]: weights(i) for i in EXACT},
    }


def check_frozen():
    current = info()
    assert current == json.loads(FROZEN.read_bytes())
    return current


def execute(action, resume):
    if action == "freeze":
        for _, suite in ENGINES:
            suite.build()
        export(FROZEN, info(), False)
    elif action == "measure":
        check_frozen()
        record(
            NATIVE / "target/release/v2-benchmark",
            JOBS,
            resume,
            weights,
            runfile,
            paths,
            timed,
        )
    else:
        check_frozen()
        for name, suite in ENGINES:
            dest = DIR / name
            dest.mkdir(exist_ok=True)
            capture(
                suite.NATIVE / "target/release/v2-benchmark",
                GROUP,
                paths(GROUP),
                suite.OPS,
                suite.weights,
                dest,
                route=light,
            )
        check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "score", "measure"))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    execute(args.action, args.resume)
