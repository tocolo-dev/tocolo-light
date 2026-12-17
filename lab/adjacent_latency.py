"""Does the best four-bit layout still help on individually timed calls?"""

import argparse
import json
from pathlib import Path

import latency
import numpy as np
import suffix_benchmark as suite
from boundary_count import EXACT
from boundary_report import export
from energy import PROCESSES, ROUNDS, digest
from profiles import PROFILES, ROOT
from suffix_report import REPORT, layout

OUTPUT = ROOT / "docs/adjacent-latency.json"
METHODS = (
    "floor",
    "direct4",
    "suffix4",
    "adjacent4",
    "packed4",
    "next_fast",
    "next_balanced",
)
GROUPS = {"everyday": EXACT, "longform": EXACT, "documents": suite.REPRESENTATIVE}
SEED = 177894614


def profile(g, i, snap, measure, resume):
    b = layout(g)[1]
    runs = {}
    for j in range(PROCESSES):
        file = suite.DIR / f"layouts-{g}-{i}-{j}.npz"
        evidence, known = latency.reference(g, i, j, snap)
        # All three layouts were checked for equality in the original report.
        # Require agreement in this process, including the discarded first pass.
        batch = json.loads(suite.runfile(g, i, j).read_bytes())
        assert batch["counts"]["adjacent4"] == known["suffix4"] == known["packed4"]
        known["adjacent4"] = batch["counts"]["adjacent4"]
        targets = {k: known[k] for k in METHODS}
        evidence.update(
            seed=SEED + j, methods=list(METHODS), study=digest(Path(__file__))
        )
        meta = file.with_suffix(".json")
        if measure and not (resume and file.exists() and meta.exists()):
            print(g, PROFILES[i][0], j, flush=True)
            latency.measure(g, i, evidence, targets, file)
        assert json.loads(meta.read_bytes()) == {**evidence, "sha256": digest(file)}
        with np.load(file, allow_pickle=False) as result:
            assert result.files == list(METHODS)
            for k in METHODS:
                z = result[k]
                assert z.shape == (ROUNDS, len(b))
                assert z.dtype == np.int64 and (z >= 0).all()
                runs.setdefault(k, []).append(z)
    return {
        "all": latency.summarize(runs, b >= 0),
        **{
            k: latency.summarize(runs, keep)
            for k, keep in latency.length_bins(b).items()
            if keep.sum() >= 100
        },
    }


def report(measure, resume):
    snap = suite.check_frozen()
    original = json.loads(REPORT.read_bytes())
    assert all(original[k] == v for k, v in snap.items())
    result = {
        "reference": snap["reference"],
        "batch": digest(REPORT),
        "driver": digest(Path(__file__)),
        "latency": digest(ROOT / "lab/latency.py"),
        "executable": snap["executable"],
        "seed": SEED,
        "processes": PROCESSES,
        "rotations": ROUNDS,
        "units": "ns",
        "quantile": "higher",
    }
    for g, ids in GROUPS.items():
        values = {PROFILES[i][0]: profile(g, i, snap, measure, resume) for i in ids}
        assert set(values) == set(original["timings"][g])
        result[g] = {
            "texts": len(layout(g)[1]),
            "families": values,
            "median": latency.typical(values),
        }
    assert snap == suite.check_frozen()
    return result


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
