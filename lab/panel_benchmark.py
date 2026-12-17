"""One resolved family at a time, with an independent reference panel."""

import argparse
import json
import subprocess

from boundary_count import EXACT
from boundary_labels import OUT, RESERVED, SUITES
from energy import (
    GROUPS,
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
    worker,
)
from panel_references import NAMES, PANEL, model
from profiles import PROFILES
from v2_benchmark import FRESH, LAB, inputs, native

NATIVE = OUT / "panel-native"
DEV = FRESH + SUITES + RESERVED
TABLES = (
    "stride3",
    "direct8",
    "corrected8",
    "pairs",
    "pooled",
    "compact",
    "bridge",
    "quad",
    "split",
)
OPS = (
    "bytes4",
    "chars4",
    "tiny",
    "fast",
    "balanced",
    "stride3",
    "direct",
    "corrected",
    "pairs",
    "pooled",
    "compact",
    "bridge",
    "quad",
    "split",
)
TIMED = OPS + ("regular", "sampled")
ALL = tuple(range(len(PROFILES)))
# Measure long-context baselines on three distinct backends.
LONG = (0, 5, 11)


def paths(group):
    if group == "panel":
        return [OUT / f"{name}.json" for name in NAMES]
    if group == "development":
        return [*inputs(FRESH), *(OUT / f"{name}.json" for name in SUITES + RESERVED)]
    return list(inputs(GROUPS[group]))


def hashes(i):
    base = PROFILES[i][0]
    return {
        p.name: digest(p)
        for p in [
            *(OUT / f"{k}-{base}.bin" for k in TABLES),
            OUT / "compact-context.bin",
        ]
    }


def build():
    light = private_crate(NATIVE, boundary=True, stride=True)
    return native(True, folder=NATIVE, light=light, source="panel_bench.rs")


def tag(i):
    return f"{PROFILES[i][2]}:{model(i)}"


def develop(exe):
    truth = [
        list(map(int, line.split()))
        for key in DEV
        for line in (LAB / key / "labels.tsv").read_text().splitlines()
    ]
    files = paths("development")
    for key, file in zip(DEV, files, strict=True):
        with (LAB / key / "texts.jsonl").open() as stream:
            assert list(map(json.loads, stream)) == json.loads(file.read_bytes())
    print("documents", len(truth), *OPS, flush=True)
    for i in EXACT:
        ref = [t[i] for t in truth]
        with worker(str(exe), files, f"dev:{model(i)}") as (_, size, command):
            assert size == len(ref) and command("verify", 0)
            counts = {op: command(op, 0) for op in OPS}
        gaps = [
            sum(abs(a - b) for a, b in zip(values, ref, strict=True))
            for values in counts.values()
        ]
        print(PROFILES[i][0], *(round(100 * g / sum(ref), 3) for g in gaps), flush=True)
        put(
            PANEL / f"dev-{i}.json",
            json.dumps({"counts": counts, "tables": hashes(i)}).encode(),
        )


def jobs():
    for i in ALL:
        yield "panel", i
    yield "panel", None
    for i in LONG:
        yield "128000", i


def path(group, i, index):
    return PANEL / f"{group}-{'node' if i is None else i}-{index}.json"


def measure(exe, resume):
    read = meter()
    weights = [hashes(i) for i in ALL]
    plan = list(jobs())
    for index in range(PROCESSES):
        offset = 11 * index
        for group, i in plan[offset:] + plan[:offset]:
            file = path(group, i, index)
            if resume and file.is_file():
                continue
            print("timing", group, "TokenX" if i is None else model(i), flush=True)
            key, methods = ("node", ("tokenx",)) if i is None else (str(exe), TIMED)
            result = observe(
                group,
                key,
                index,
                read,
                ROUNDS,
                MILLIS,
                paths(group),
                methods,
                tag(0 if i is None else i),
            )
            result["tables"] = {} if i is None else weights[i]
            put(file, json.dumps(result).encode())
    assert weights == [hashes(i) for i in ALL]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tasks", nargs="+", choices=("test", "develop", "measure", "resume")
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    exe = build()
    for task in args.tasks:
        if task == "test":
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
        elif task == "develop":
            develop(exe)
        else:
            measure(exe, task == "resume")
