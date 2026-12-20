"""Evaluate only after committing the policy, weights and input hashes."""

import argparse
import json
import os

import numpy as np
from accuracy import assignment, metrics, write_csv
from build import HERE, OUT
from labels import EXACT, PILOT, PROFILES, group_counts, inputs, run
from measure import startup, timed
from quiet import Gate
from short import EXE
from short_check import check_assets

GROUPS = ("short_commands", "short_clinc", "short_prompts", "short_mixed")
METHODS = (
    "segmented",
    "five",
    "stride",
    "long512",
    "long4096",
    "sel",
    "bytes4",
    "chars4",
)
CUTOFF = {"long512": 512, "long4096": 4096}


def reference(group, i):
    return group_counts("short", i, group)


def verify():
    check_assets(EXACT)
    assert (HERE / "short_inputs.json").read_bytes() == (
        OUT / "short_inputs/manifest.json"
    ).read_bytes()
    run(
        GROUPS,
        EXACT,
        "short",
        independent=True,
        executable=EXE,
        policies=(*METHODS, "scan", "words"),
        check_sample=False,
    )
    rows = []
    for group in GROUPS:
        name = group.removeprefix("short_")
        texts = [s for p in inputs(group) for s in json.loads(p.read_bytes())]
        n = np.array([len(s.encode()) for s in texts])
        spaces = np.array([" " in s[1:] for s in texts])
        ids = json.loads((OUT / "short_inputs" / (name + "-ids.json")).read_bytes())
        category = np.array([key for key, _ in ids])
        data = [reference(group, i) for i in EXACT]
        for i, d in zip(EXACT, data, strict=True):
            np.testing.assert_array_equal(d["segmented"], d["scan"])
            np.testing.assert_array_equal(d["segmented"], d["words"])
            np.testing.assert_array_equal(d["y"], d["regular"])
            for k in ("segmented", "stride", "long512", "long4096"):
                z = d[k]
                assert ((z >= 1) & (z <= n)).all()
                above = n > CUTOFF.get(k, 128)
                np.testing.assert_array_equal(z[above], d["five"][above])
            if PROFILES[i][0] == "mistral-legacy":
                np.testing.assert_array_equal(d["segmented"], d["five"])
        # Report short prompts without an internal ASCII space separately.
        # For an individual locale or source, all lengths are included.
        parts = {
            ("short", "space"): (n <= 128) & spaces,
            ("short", "no_space"): (n <= 128) & ~spaces,
            ("long", "above_128"): n > 128,
        }
        parts.update({("source", key): category == key for key in np.unique(category)})
        for (kind, key), ix in parts.items():
            if not ix.any():
                continue
            for k in ("segmented", "five", "sel"):
                y = np.stack([r["y"][ix] for r in data])
                z = np.stack([r[k][ix] for r in data])
                rows.append(
                    {
                        "group": name,
                        "subset": kind,
                        "name": key,
                        "method": k,
                        "strings": int(ix.sum()),
                        "profiles": len(EXACT),
                        **metrics(y, z),
                    }
                )
    assignment("short", shortlist=METHODS)
    write_csv("short_sources.csv", rows)


def times():
    check_assets(PILOT)
    gate = Gate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    jobs = [(g, i, ["regular", *METHODS]) for i in PILOT for g in GROUPS]
    timed(gate, OUT / "trials/short", jobs, executable=EXE, lookup=reference)
    startup(
        gate,
        executable=EXE,
        stage="first_count",
        policies=("regular", "segmented", "five", "sel"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "time"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"verify": verify, "time": times}[parser.parse_args().mode]()
