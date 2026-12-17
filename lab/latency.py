"""Time shuffled Rust calls one at a time and audit them against the batch meter."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import numpy as np
import suffix_benchmark as suite
from boundary_report import export, validate
from energy import PROCESSES, ROUNDS, digest, put, worker
from panel_references import model
from profiles import PROFILES, ROOT
from suffix_benchmark import DIR, EXE, REPRESENTATIVE, paths
from suffix_report import REPORT, layout

OUTPUT = ROOT / "docs/latency.json"
GROUPS = ("everyday", "documents", "longform")
METHODS = (
    "bytes4",
    "chars4",
    "direct4",
    "suffix2",
    "suffix3",
    "suffix4",
    "adjacent3",
    "packed3",
    "packed4",
    "next_fast",
    "next_balanced",
    "regular",
    "sampled",
)
SEED = 15549821


def reference(group, i, index, snap):
    name = PROFILES[i][0]
    file = suite.runfile(group, i, index)
    batch = json.loads(file.read_bytes())
    validate(
        batch,
        group,
        "exact:" + model(i),
        index,
        snap["inputs"][group],
        snap["parameters"][name],
        suite.timed(group),
    )
    assert batch["executable"] == snap["executable"]
    counts = batch["counts"]
    size = len(counts["regular"])
    targets = {"floor": [0] * size}
    targets.update((k, counts[k]) for k in METHODS if k in counts)
    evidence = {
        "executable": digest(EXE),
        "driver": digest(Path(__file__)),
        "meter": digest(file),
        "size": size,
        "methods": list(targets),
        "seed": SEED + index,
        "rounds": ROUNDS,
    }
    return evidence, targets


def measure(group, i, evidence, targets, file):
    rng = random.Random(evidence["seed"])
    with worker(str(EXE), ["--latency", *paths(group)], "exact:" + model(i)) as (
        _,
        n,
        command,
    ):
        assert n == evidence["size"]
        observations = {k: [] for k in targets}
        # Discard a complete warm-up pass. Each scored pass uses the
        # same input permutation across methods, varying between passes.
        for round_index in range(ROUNDS + 1):
            order = list(targets)
            rng.shuffle(order)
            seed = rng.randrange(1, 1 << 64)
            for key in order:
                values = np.asarray(command(key, seed), dtype=np.int64)
                assert values.shape == (n, 2)
                np.testing.assert_array_equal(values[:, 0], targets[key])
                if round_index:
                    observations[key].append(values[:, 1])
    with file.open("wb") as out:
        np.savez(out, **observations)
    put(
        file.with_suffix(".json"),
        json.dumps({**evidence, "sha256": digest(file)}).encode(),
    )


def summarize(runs, use):
    out = {}
    for key, samples in runs.items():
        values = np.stack(samples)[:, :, use]
        q = np.quantile(values, [0.5, 0.95, 0.99], method="higher")
        out[key] = dict(zip(("p50", "p95", "p99"), map(int, q), strict=True))
    return out


def profile(group, i, snap, record, resume):
    times = {}
    b = layout(group)[1]
    for index in range(PROCESSES):
        file = DIR / f"latency-{group}-{i}-{index}.npz"
        evidence, targets = reference(group, i, index, snap)
        assert evidence["size"] == len(b)
        if record and not (
            resume and file.exists() and file.with_suffix(".json").exists()
        ):
            print("Timing", group, PROFILES[i][0], index, flush=True)
            measure(group, i, evidence, targets, file)
        saved = json.loads(file.with_suffix(".json").read_bytes())
        assert saved == {**evidence, "sha256": digest(file)}
        with np.load(file, allow_pickle=False) as result:
            assert result.files == list(targets)
            for k in targets:
                values = result[k]
                assert values.shape == (ROUNDS, len(b))
                assert np.issubdtype(values.dtype, np.integer) and (values >= 0).all()
                times.setdefault(k, []).append(values)
    return {
        "all": summarize(times, b >= 0),
        **{
            name: summarize(times, use)
            for name, use in length_bins(b).items()
            if use.sum() >= 100
        },
    }


def length_bins(b):
    return {
        "through_128": b <= 128,
        "129_to_2048": (128 < b) & (b <= 2048),
        "2049_to_8192": (2048 < b) & (b <= 8192),
        "above_8192": b > 8192,
    }


def typical(profiles):
    sample = next(iter(profiles.values()))
    return {
        section: {
            method: {
                k: median(row[section][method][k] for row in profiles.values())
                for k in fields
            }
            for method, fields in block.items()
        }
        for section, block in sample.items()
    }


def report(record, resume):
    snap = suite.check_frozen()
    original = json.loads(REPORT.read_bytes())
    assert all(original[k] == v for k, v in snap.items())
    out = {
        "reference": snap["reference"],
        "batch": digest(REPORT),
        "driver": digest(Path(__file__)),
        "executable": snap["executable"],
        "seed": SEED,
        "processes": PROCESSES,
        "rotations": ROUNDS,
        "units": "ns",
        "quantile": "higher",
    }
    for group in GROUPS:
        families = {
            PROFILES[i][0]: profile(group, i, snap, record, resume)
            for i in REPRESENTATIVE
        }
        b = layout(group)[1]
        out[group] = {
            "texts": len(b),
            "sizes": {k: int(v.sum()) for k, v in length_bins(b).items()},
            "families": families,
            "median": typical(families),
        }
    assert suite.check_frozen() == snap
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.check and args.measure:
        cli.error("Check after measuring")
    export(OUTPUT, report(args.measure, args.resume), args.check)
