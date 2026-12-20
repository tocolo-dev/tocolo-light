"""Guard all warm measurements and process startup observations on this host."""

import argparse
import json
import os
import random
import subprocess
import time
from contextlib import contextmanager

import energy
import energy_report
import numpy as np
from build import OUT, PIN, digest
from labels import EXE, PILOT, SIZES, group_counts, inputs, model
from quiet import Gate

PROCESSES = 3
ROUNDS = 5
MILLIS = 55
BASE = [
    "regular",
    "sampled",
    "bytes4",
    "chars4",
    "sel",
    "specialized",
    "five",
    "single",
    "selective",
    "six",
    "hybrid",
]
DETAIL = [
    "direct4",
    "next_fast",
    "selective",
    "next_balanced",
    "fast",
    "balanced",
    "full",
    "universal",
    "five64",
    "fivewide",
    "six",
    "precise",
    "sprint",
    "brief",
]
CASES = ("reserve_cmd", "everyday", "longform")


@contextmanager
def observe_idle():
    # Keep a process observable before and after its last high-CPU operation
    # so the CPU sampler sees a final pair of task counters. Outside timing.
    original = energy.worker

    @contextmanager
    def worker(*args):
        with original(*args) as peer:
            time.sleep(0.4)
            yield peer
            time.sleep(0.4)

    energy.worker = worker
    try:
        yield
    finally:
        energy.worker = original


def references(g, i):
    if g.startswith("repeat_"):
        return group_counts("repeat", i, g)
    if g.startswith("size"):
        return group_counts("by_size", i, g)
    if g.startswith("test_"):
        return group_counts("heldout", i, g)
    return group_counts("validation", i, g)


def timed(
    gate,
    folder,
    jobs,
    serial=False,
    processes=PROCESSES,
    *,
    executable=EXE,
    lookup=references,
):
    folder.mkdir(exist_ok=True, parents=True)
    energy.OUT = OUT / "task"
    read = energy.meter()
    if serial:
        os.environ["RAYON_NUM_THREADS"] = "1"
    elif "RAYON_NUM_THREADS" in os.environ:
        raise RuntimeError("Remove RAYON_NUM_THREADS for default parallelism")
    binary = digest(executable)
    energy_report.ROUNDS = ROUNDS
    for index in range(processes):
        shift = (3 * index) % len(jobs)
        for g, i, methods in jobs[shift:] + jobs[:shift]:
            file = folder / f"{g}-{i}-{index}.json"
            paths = inputs(g)
            if file.exists():
                row = json.loads(file.read_bytes())
                assert row["binary"] == binary and row["methods"] == methods
                assert row["files"] == {p.name: digest(p) for p in paths}
                continue
            truth = lookup(g, i)
            if "regular" not in truth:
                truth["regular"] = truth["y"]

            def run(g=g, index=index, paths=paths, methods=methods, i=i):
                return energy.observe(
                    g,
                    str(executable),
                    index,
                    read,
                    ROUNDS,
                    MILLIS,
                    paths,
                    methods,
                    model=model(i),
                )

            with observe_idle():
                r = gate.run(run)
            values = r.pop("counts")
            for k, z in values.items():
                if k in truth:
                    np.testing.assert_array_equal(z, truth[k], err_msg=k)
                elif k == "sampled":
                    # These two input sets are smaller than the default
                    # sampler's minimum required window budget.
                    assert (
                        max(
                            len(t.encode())
                            for p in paths
                            for t in json.loads(p.read_bytes())
                        )
                        <= 131072
                    )
                    np.testing.assert_array_equal(z, truth["y"])
                else:
                    raise KeyError(k)
            targets = truth["y"]
            r.update(
                binary=binary,
                reference=PIN,
                n=len(targets),
                total=int(targets.sum()),
                serial=serial,
                methods=methods,
            )
            speeds = {
                k: energy_report.timing([r], k, r["n"], r["total"]) for k in methods
            }
            file.write_text(json.dumps(r))
            print(
                "accepted",
                g,
                i,
                index,
                "background",
                round(r["load"]["during"]["background_peak"], 3),
                " ".join(f"{k}={v['ns']:.1f}" for k, v in speeds.items()),
                flush=True,
            )


def startup(
    gate,
    *,
    executable=EXE,
    stage="activation",
    policies=("regular", "sel", "specialized", "five"),
):
    directory = OUT / stage
    directory.mkdir(exist_ok=True)
    binary = digest(executable)
    for i in PILOT:
        path = directory / f"{i}.json"
        if path.exists():
            assert json.loads(path.read_text())["binary"] == binary
            continue

        def run(i=i):
            rng = random.Random(39262 + i)
            samples = {k: [] for k in policies}
            for _ in range(9):
                methods = list(samples)
                rng.shuffle(methods)
                for k in methods:
                    # Pause outside the child timer. Short-lived processes can
                    # otherwise spend a large fraction of a CPU sample on
                    # overlapping teardown, loading and parallel initialization.
                    time.sleep(0.12)
                    command = [executable, k + ":" + model(i)]
                    ns, value = json.loads(subprocess.check_output(command))
                    assert value and ns > 0
                    samples[k].append(ns)
            return {"binary": binary, "model": model(i), "samples": samples}

        r = gate.run(run)
        path.write_text(json.dumps(r))
        print(i, {k: int(np.median(z)) for k, z in r["samples"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("profiles", "compare", "curve", "serial", "activation", "sealed"),
    )
    stage = parser.parse_args().stage
    if not __debug__:
        raise RuntimeError("Use checks")
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    if stage == "activation":
        return startup(gate)
    if stage == "profiles":
        jobs = [(g, i, BASE) for i in PILOT for g in CASES]
    elif stage == "compare":
        jobs = [(g, 0, ["regular", "sel", "five", *DETAIL]) for g in CASES]
    elif stage == "curve":
        jobs = [(f"size{n}", 0, BASE) for n in SIZES]
    elif stage == "serial":
        jobs = [
            (f"size{n}", 0, ["regular", "sampled", "five"]) for n in SIZES if n >= 65536
        ]
    else:
        jobs = [
            ("test_" + g, 0, BASE) for g in ("commands", "mixed", "rust", "documents")
        ]
    timed(gate, OUT / "trials" / stage, jobs, serial=stage == "serial")


if __name__ == "__main__":
    main()
