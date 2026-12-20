"""Follow-up on unseen, intact documents. See contexts.md before running."""

import argparse
import json
import os
import subprocess

import numpy as np
from accuracy import assignment, metrics, write_csv
from build import HERE, OUT, put, verify_export
from labels import EXACT, PILOT, group_counts, inputs, run
from measure import timed
from quiet import Gate
from short import CRATE
from short_check import check_assets

GROUP = "contexts"
BIN = CRATE / "target/release/sweep"
METHODS = (
    "sel",
    "segmented",
    "windows",
    "corrected",
    "balanced",
    "v3_scan",
    "universal",
    "bytes4",
    "chars4",
    "sample1024",
    "sampled",
)


def build():
    verify_export()
    put(CRATE / "src/bin/sweep.rs", (HERE / "contexts.rs").read_bytes())
    flags = ["--locked", "--offline", "-j1", "--release", "--bin", "sweep"]
    subprocess.run(
        ["cargo", "clippy", *flags, "--", "-D", "warnings"], cwd=CRATE, check=True
    )
    subprocess.run(["cargo", "build", *flags], cwd=CRATE, check=True)


def reference(group, i):
    return group_counts(GROUP, i, group)


def verify():
    check_assets(EXACT)
    assert (HERE / "context_inputs.json").read_bytes() == (
        OUT / "context_inputs/manifest.json"
    ).read_bytes()
    (path,) = inputs(GROUP)
    sizes = np.array([len(t.encode()) for t in json.loads(path.read_bytes())])
    assert np.all((sizes > 4096) & (sizes <= 131072))
    run(
        [GROUP],
        EXACT,
        GROUP,
        independent=True,
        executable=BIN,
        policies=(*METHODS[:-1], "fallback1024"),
        check_sample=True,
    )
    data = [reference(GROUP, i) for i in EXACT]
    for d in data:
        np.testing.assert_array_equal(d["regular"], d["y"])
        for sampler, flag in (("sampled", "fallback"), ("sample1024", "fallback1024")):
            keep = d[flag].astype(bool)
            np.testing.assert_array_equal(d[sampler][keep], d["y"][keep])
        for k in ("segmented", "windows", "corrected"):
            assert ((d[k] >= 1) & (d[k] <= sizes)).all()
    assignment(GROUP, shortlist=METHODS)
    ids = json.loads((OUT / "context_inputs/contexts-ids.json").read_bytes())
    source = np.array([k for k, _ in ids])
    rows = []
    for name in np.unique(source):
        idx = source == name
        y = np.stack([d["y"][idx] for d in data])
        for k in METHODS:
            estimates = np.stack([d[k][idx] for d in data])
            rows.append(
                {
                    "source": name,
                    "texts": int(idx.sum()),
                    "bytes": int(sizes[idx].sum()),
                    "method": k,
                    "profiles_at_most5": int(
                        (20 * np.abs(y - estimates).sum(axis=1) <= y.sum(axis=1)).sum()
                    ),
                    **metrics(y, estimates),
                }
            )
    write_csv("contexts_sources.csv", rows)


def times():
    check_assets(PILOT)
    gate = Gate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    jobs = [(GROUP, i, ["regular", *METHODS]) for i in PILOT]
    timed(gate, OUT / "trials" / GROUP, jobs, executable=BIN, lookup=reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("build", "verify", "time"))
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "verify": verify, "time": times}[parser.parse_args().op]()
