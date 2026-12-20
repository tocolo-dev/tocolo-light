"""Check whether batching narrows the speed gap. Use the existing Rayon pool."""

import argparse
import json
import os
import random
import subprocess

import energy
import energy_report
import numpy as np
from build import FIELD, HERE, OUT, PIN, PROJECT, digest, put, verify_export
from labels import group_counts, inputs, model
from measure import MILLIS, PROCESSES, ROUNDS, observe_idle
from quiet import Gate

CRATE = OUT / "batches"
EXE = FIELD / "target/release/cascade"
METHODS = ["regular", "batch", "five", "five_parallel", "sel", "sel_parallel", "bytes4"]
SEED = 483177


def build():
    verify_export()
    manifest = (
        (FIELD / "Cargo.toml").read_text().replace('name="shootout"', 'name="cascade"')
    )
    manifest = "".join(
        line
        for line in manifest.splitlines(keepends=True)
        if not line.startswith("legacy=")
    ).replace('serde_json="1"', 'serde_json="1"\nrayon="=1.12.0"')
    lock = (
        (HERE / "Cargo.lock")
        .read_text()
        .replace('name = "shootout"', 'name = "cascade"')
    )
    lock = lock.replace('[[package]]\nname = "policy-light"\nversion = "0.1.0"\n\n', "")
    lock = lock.replace(
        ' "policy-light",\n "serde_json",',
        ' "rayon",\n "serde_json",',
    )
    put(CRATE / "Cargo.toml", manifest.encode())
    put(CRATE / "Cargo.lock", lock.encode())
    put(CRATE / "src/main.rs", (HERE / "batch.rs").read_bytes())
    put(CRATE / "src/metered.rs", (PROJECT / "lab/metered.rs").read_bytes())
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "-j1",
            "--bin",
            "cascade",
            "--target-dir",
            FIELD / "target",
        ],
        cwd=CRATE,
        check=True,
    )


def shuffled(group):
    texts = [t for p in inputs(group) for t in json.loads(p.read_bytes())]
    indices = list(range(len(texts)))
    random.Random(SEED).shuffle(indices)
    path = OUT / "ordered" / (group + ".json")
    put(path, json.dumps([texts[i] for i in indices], ensure_ascii=False).encode())
    counts = group_counts("validation", 0, group)
    return path, {k: counts[k][indices] for k in ("y", "five", "sel", "bytes4")}


def trial(gate, read, folder, group, size, index):
    path, counts = shuffled(group)
    n = len(counts["y"])
    name = f"{group}-{size}"
    file = folder / f"{name}-{index}.json"
    if file.exists():
        old = json.loads(file.read_text())
        assert old["binary"] == digest(EXE) and old["files"][path.name] == digest(path)
        assert old["methods"] == METHODS and old["batch_size"] == size
        return

    def run():
        return energy.observe(
            name,
            str(EXE),
            index,
            read,
            ROUNDS,
            MILLIS,
            [path],
            METHODS,
            model=f"{size}:{model(0)}",
        )

    with observe_idle():
        r = gate.run(run)
    for k, z in r.pop("counts").items():
        key = k.removesuffix("_parallel")
        if key in ("regular", "batch"):
            key = "y"
        np.testing.assert_array_equal(
            z, np.add.reduceat(counts[key], np.arange(0, n, size))
        )
    r.update(
        reference=PIN,
        binary=digest(EXE),
        n=n,
        total=int(counts["y"].sum()),
        batch_size=size,
        methods=METHODS,
    )
    file.write_text(json.dumps(r))
    rates = {k: energy_report.timing([r], k, n, r["total"]) for k in METHODS}
    print(
        "accepted",
        name,
        index,
        " ".join(f"{k}={v['ns']:.1f}" for k, v in rates.items()),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "default", "one", "four"))
    action = parser.parse_args().action
    if not __debug__:
        raise RuntimeError("Use checks")
    if action == "build":
        build()
        return
    if action == "default":
        assert "RAYON_NUM_THREADS" not in os.environ
    else:
        os.environ["RAYON_NUM_THREADS"] = "1" if action == "one" else "4"
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    folder = OUT / "batch" / action
    folder.mkdir(exist_ok=True, parents=True)
    energy.OUT = OUT / "task"
    read = energy.meter()
    energy_report.ROUNDS = ROUNDS
    cases = [("everyday", n) for n in (16, 256, 4096)] + [("reserve_cmd", 256)]
    if action != "default":
        cases = [("everyday", 4096)]
    for j in range(PROCESSES):
        for g, n in cases[j:] + cases[:j]:
            trial(gate, read, folder, g, n, j)


if __name__ == "__main__":
    main()
