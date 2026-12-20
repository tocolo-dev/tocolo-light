"""Diagnostic only. Attribute held-out misses to sampling and scoring separately."""

import json
import subprocess

import numpy as np
from accuracy import metrics
from build import control
from cache_lab import LAB, OUT, csv_out, worker
from fresh import GROUPS, input_file
from labels import EXACT, PROFILES

SOURCE = "fd0f2216c585ac105342946e5e098ef9580c6f35"
RUST = r"""
#![forbid(unsafe_code)]
use std::{env, fs};
use light::v3::{Mode,experimental::{Compact,Segmented}};
fn main() {
    let mut args = env::args().skip(1);
    let x=fs::read(args.next().unwrap()).unwrap();
    let y=fs::read(args.next().unwrap()).unwrap();
    let sm=Compact::from_weights(&x).unwrap();
    let lg=Segmented::from_weights(&y).unwrap();
    assert_eq!(sm.profile(),lg.profile());
    let mut rows=Vec::new();
    for file in args {
        let texts:Vec<String>=serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
        for s in texts{
            rows.push((sm.tokens(&s),lg.tokens(&s),Mode::Selective.payload(s.len())));
        }
    }
    println!("{}",serde_json::to_string(&rows).unwrap());
}
"""


def all_bytes(path, src):
    if path in {
        "src/v3/mod.rs",
        "src/v3/segmented.rs",
        "src/v3/experimental.rs",
        "src/v3/compact.rs",
    }:
        src = control(path, SOURCE).decode()
    if path == "src/v3/segmented.rs":
        original = "let cap = budget(n);"
        assert src.count(original) == 1
        src = src.replace(original, "let cap=budget(n).max(n);")
    return src


def diagnose():
    binary = worker("coverage", RUST, all_bytes)
    files = [input_file(g) for g in GROUPS]
    lengths = np.array(
        [len(x.encode()) for p in files for x in json.loads(p.read_bytes())]
    )
    labels = np.array(
        [k for g in GROUPS for k, _ in json.loads(input_file(g, True).read_bytes())]
    )
    truth = []
    counts = {k: [] for k in ("compact", "segmented", "full_compact", "full_segmented")}
    payload = None
    for i in EXACT:
        name = PROFILES[i][0]
        args = [binary, LAB / f"packs/{name}.tlc", OUT / f"packs/{name}.tlw", *files]
        raw = json.loads(subprocess.check_output(args))
        sm, lg, n = np.asarray(raw, dtype=np.int64).T
        if payload is not None:
            np.testing.assert_array_equal(payload, n)
        payload = n
        with np.load(LAB / f"scored/{i}.npz") as valid:
            truth.append(valid["y"])
            edges = valid["slices"]
            for k, v in (("compact", sm), ("segmented", lg)):
                z = valid[k]
                counts[k].append(z)
                counts["full_" + k].append(v)
                np.testing.assert_array_equal(z[n == lengths], v[n == lengths])
    y = np.stack(truth)
    values = {k: np.stack(v) for k, v in counts.items()}
    rows, extremes = [], []
    for j, g in enumerate(GROUPS):
        a, b = edges[j : j + 2]
        target = y[:, a:b]
        sampled = payload[a:b] < lengths[a:b]
        for k, z in values.items():
            for label, mask in (("all", sampled | ~sampled), ("sampled", sampled)):
                if not mask.any():
                    continue
                t = target[:, mask]
                v = z[:, a:b][:, mask]
                rows.append(
                    dict(
                        group=g,
                        subset=label,
                        n=int(mask.sum()),
                        method=k,
                        tokens=int(t.sum()),
                        absolute=int(abs(v - t).sum()),
                        **metrics(t.flatten(), v.flatten()),
                    )
                )
        diff = values["compact"][:, a:b] - target
        # Report aggregate extrema without original IDs, paths or text.
        for direction, loc in (("under", diff.argmin()), ("over", diff.argmax())):
            i, index = np.unravel_index(loc, diff.shape)
            offset = index + a
            extremes.append(
                dict(
                    group=g,
                    direction=direction,
                    source=labels[offset],
                    family=PROFILES[EXACT[i]][0],
                    total_bytes=lengths[offset],
                    payload=payload[offset],
                    truth=y[i, offset],
                    **{k: v[i, offset] for k, v in values.items()},
                )
            )
    csv_out("coverage.csv", rows)
    csv_out("extremes.csv", extremes)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    diagnose()
