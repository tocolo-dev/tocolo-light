"""Measure the frozen stride-three prototypes against the public and lab baselines."""

import argparse
import json
import subprocess

from boundary_benchmark import files, prepare_sets
from boundary_labels import OUT, RESERVED
from energy import MILLIS, MODEL, ROUNDS, digest, meter, observe, private_crate
from profiles import PROFILES
from v2_benchmark import native

NATIVE = OUT / "stride-native"
DIR = OUT / "stride"
OPS = (
    "bytes4",
    "chars4",
    "stride3_small",
    "stride3",
    "fast",
    "balanced",
    "switch512",
    "direct_auto",
    "corrected_auto",
)
TIMED = OPS + ("regular", "sampled")
EXACT = [i for i, p in enumerate(PROFILES) if p[2] == "exact"]
# The new set is primary. The other groups check earlier observations,
# including English and language-mixed long contexts.
JOBS = (
    ("reserved", MODEL, 7),
    ("reserved", "gpt-4", 3),
    ("mix", MODEL, 3),
    ("new", MODEL, 3),
    ("512", MODEL, 3),
    ("128000", MODEL, 3),
)


def paths(group, model):
    if group == "reserved":
        return [OUT / f"{name}.json" for name in RESERVED]
    return files(group, model)


def tables(family):
    return {
        path.name: digest(path)
        for key in ("stride3", "direct8", "corrected8")
        for path in [OUT / f"{key}-{family}.bin"]
    }


def build():
    light = private_crate(NATIVE, boundary=True, stride=True)
    return native(True, folder=NATIVE, light=light, source="stride_bench.rs")


def run(task):
    if task == "prepare":
        prepare_sets(RESERVED)
        return
    exe = build()
    if task == "test":
        subprocess.run(
            ["cargo", "test", "--offline", "--release", "-p", "tocolo-light", "--lib"],
            cwd=NATIVE,
            check=True,
        )
        return
    DIR.mkdir(exist_ok=True)
    sample = meter()
    hashes = {model: tables(family) for family, model, _ in PROFILES[:2]}
    for i in range(max(job[-1] for job in JOBS)):
        for group, model, rounds in JOBS[i:] + JOBS[:i]:
            if i >= rounds:
                continue
            runtimes = [(str(exe), TIMED, "native"), ("node", ("tokenx",), "node")]
            if i % 2:
                runtimes.reverse()
            for key, methods, runtime in runtimes:
                data = observe(
                    group,
                    key,
                    i,
                    sample,
                    ROUNDS,
                    MILLIS,
                    paths(group, model),
                    methods,
                    model,
                )
                data["tables"] = hashes[model]
                (DIR / f"{group}-{model}-{runtime}-{i}.json").write_text(
                    json.dumps(data)
                )
    for family, model, _ in PROFILES[:2]:
        if hashes[model] != tables(family):
            raise ValueError("Weights changed during measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=("prepare", "test", "measure"))
    for task in parser.parse_args().tasks:
        run(task)
