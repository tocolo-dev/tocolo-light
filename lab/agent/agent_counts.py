"""Predict raw-text counts and validate per-turn reference IDs. No timing here."""

import argparse
import itertools
import json
import os
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "climb"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache"))
import energy
import numpy as np
import truth
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import PROFILES, model
from native import EXE
from traces import HERE, ISSUES, LAB, MANIFEST, REPORT, ROOT, STEPS, episodes
from truth import MODELS, root_file, table

WHOLE = (
    "regular",
    "sampled",
    "hf",
    "pair",
    "half",
    "scan",
    "both_scan",
    "bytes4",
    "chars4",
)
APPEND = (
    "regular",
    "hf",
    "stream",
    "sampled",
    "pair",
    "half",
    "scan",
    "auto",
    "rolling",
    "both",
    "both_scan",
    "legacy",
    "pair_add",
    "exact_add",
    "hf_add",
    "bytes4",
    "bytes_add",
    "chars4",
)
SEEDED = (
    "rolling",
    "both",
    "pair_add",
    "exact_add",
    "hf_add",
    "bytes_add",
    "correct",
    "quick1",
    "quick2",
    "quick4",
)


def pack(i):
    name = PROFILES[i][0] + "-plain128.tlp"
    expected = json.loads((HERE.parent / "cache/plain_packs.json").read_bytes())[name]
    assert digest(LAB / "plain" / name) == expected
    return expected


def definition(i, exe=EXE):
    return {
        "profile": i,
        "model": model(i),
        "reference": PIN,
        "pack": pack(i),
        "binary": digest(exe),
        "worker_lock": digest(HERE / "Cargo.lock"),
        "episodes": digest(MANIFEST),
        "truth": truth.metadata(i),
    }


def paths(i, k, timed=False):
    paths = [root_file(i, timed)]
    if k.startswith("hf"):
        paths.append(table(i))
    return paths


def worker(i, k, timed=False, exe=EXE):
    return energy.worker(str(exe), paths(i, k, timed), k + ":" + model(i))


@dataclass(frozen=True)
class Panel:
    root: Path = ROOT
    output: Path = REPORT
    exe: Path = EXE
    paths: Callable = paths
    worker: Callable = worker
    definition: Callable = definition
    verify: Callable = truth.verify
    episodes: Callable = episodes
    methods: tuple = APPEND
    whole: tuple = WHOLE
    steps: int = STEPS
    seeded: tuple = SEEDED


FIRST = Panel()


def predictions(i, k, panel=FIRST):
    with panel.worker(i, k) as (_, n, cmd):
        assert n == ISSUES
        assert cmd("seed", 1) > 0 and cmd("advance", 1) > 0
        values = cmd("values", 0)
        seq = np.asarray(values, dtype=np.int64).reshape(panel.steps + 1, n).T
        assert np.all(seq > 0)
        if k in panel.whole:
            assert cmd("whole", 1) > 0
            answers = np.asarray(cmd("values", 0)[:n])
            np.testing.assert_array_equal(answers, seq[:, -1], err_msg=k)
    return seq


def label(i, panel=FIRST):
    meta = panel.definition(i)
    labels = panel.verify(i)
    y = np.array([[entry[0] for entry in row] for row in labels], dtype=np.int64)
    assert y.shape == (ISSUES, panel.steps + 1) and (np.diff(y) > 0).all()
    observed = json.loads(
        subprocess.check_output(
            [panel.exe, "hf_ids:" + model(i), *panel.paths(i, "hf")]
        )
    )
    assert len(observed) == ISSUES and all(
        len(row) == panel.steps + 1 for row in observed
    )
    hf_ids = np.asarray(
        [
            [a[1] == b[1] for a, b in zip(row, other, strict=True)]
            for row, other in zip(labels, observed, strict=True)
        ]
    )
    hf_counts = np.array([[x[0] for x in row] for row in observed], dtype=np.int64)
    print(
        model(i),
        "HF ID differences",
        np.count_nonzero(~hf_ids),
        "count differences",
        np.count_nonzero(y != hf_counts),
        flush=True,
    )
    values = {"truth": y, "hf_id_match": hf_ids}
    for k in panel.methods:
        v = predictions(i, k, panel)
        if k in ("stream", "regular"):
            np.testing.assert_array_equal(v, y, err_msg=k)
        if k == "hf":
            np.testing.assert_array_equal(v, hf_counts)
        if k in panel.seeded:
            np.testing.assert_array_equal(v[:, 0], y[:, 0], err_msg=k)
        values[k] = v
        print("checked", model(i), k, flush=True)
    assert panel.definition(i) == meta
    # A seed is held fixed. Both modes see exactly the same changes.
    np.testing.assert_array_equal(np.diff(values["auto"]), np.diff(values["rolling"]))
    json_out(
        panel.root / f"predictions-{i}.json",
        {"meta": meta, "counts": {k: v.tolist() for k, v in values.items()}},
    )


def read(i, panel=FIRST):
    data = json.loads((panel.root / f"predictions-{i}.json").read_bytes())
    assert data["meta"] == panel.definition(i)
    values = {k: np.array(v) for k, v in data["counts"].items()}
    assert set(values) == {"truth", "hf_id_match", *panel.methods}
    assert {v.shape for v in values.values()} == {(ISSUES, panel.steps + 1)}
    y = values["truth"]
    assert np.array_equal(y, values["regular"]) and np.array_equal(y, values["stream"])
    return values


def stats(actual, predicted):
    err = predicted - actual
    assert (actual > 0).all()
    n = int(actual.size)
    frac = 100.0 * err / actual
    return {
        "observations": n,
        "tokens": int(actual.sum()),
        "wape_pct": round(100.0 * float(abs(err).sum()) / int(actual.sum()), 6),
        "bias_pct": round(100.0 * float(err.sum()) / int(actual.sum()), 6),
        "mae": round(float(abs(err).mean()), 4),
        "p95_abs": int(np.quantile(abs(err), 0.95, method="higher")),
        "p95_ape_pct": round(float(np.quantile(abs(frac), 0.95, method="higher")), 5),
        "largest_under": int(max(0, -err.min())),
        "largest_over": int(max(0, err.max())),
        "worst_under_pct": round(max(0.0, -float(frac.min())), 5),
        "under5": int((20 * predicted < 19 * actual).sum()),
        "under10": int((10 * predicted < 9 * actual).sum()),
        "different": int(np.count_nonzero(err)),
    }


def comparison(y, v):
    # Absolute differences over all turns include a case even if the
    # estimated total decreases. Never truncate or take absolute predictions.
    change = (np.diff(y), np.diff(v))
    total = (y[:, 1:], v[:, 1:])
    end = (y[:, -1], v[:, -1])
    net = (y[:, -1] - y[:, 0], v[:, -1] - v[:, 0])
    return {"delta": change, "total": total, "end": end, "net": net}


def report(source=FIRST):
    rows, control, grouped = [], [], []
    data = source.episodes()
    lengths = np.array([[len(t.encode()) for t in row[1:]] for row in data])
    finals = np.array([sum(len(t.encode()) for t in row) for row in data])
    for i in MODELS:
        counts = read(i, source)
        source.verify(i)
        y = counts["truth"]
        control.append(
            {
                "profile": i,
                "model": model(i),
                "requests": y.size,
                "hf_ids_differ": int((~counts["hf_id_match"]).sum()),
                "hf_counts_differ": int((y != counts["hf"]).sum()),
                "tocolo_differ": int((y != counts["regular"]).sum()),
                "tocolo_stream_differ": int((y != counts["stream"]).sum()),
                "truth_hash": digest(source.root / f"reference-{i}.json"),
                "output_hash": digest(source.root / f"predictions-{i}.json"),
            }
        )
        for k in source.methods:
            comparisons = comparison(y, counts[k])
            for panel, (a, b) in comparisons.items():
                rows.append({"profile": i, "method": k, "metric": panel, **stats(a, b)})
            for panel, sizes, limits in [
                ("delta", lengths, [0, 1024, 4096, 16384, 1 << 30]),
                ("end", finals, [0, 131072, 262144, 1 << 30]),
            ]:
                a, b = comparisons[panel]
                for lo, hi in itertools.pairwise(limits):
                    mask = (sizes > lo) & (sizes <= hi)
                    if mask.any():
                        grouped.append(
                            dict(
                                profile=i,
                                method=k,
                                metric=panel,
                                min_bytes=lo + 1,
                                max_bytes=hi,
                                **stats(a[mask], b[mask]),
                            )
                        )
    csv_out("accuracy.csv", rows, source.output)
    csv_out("controls.csv", control, source.output)
    csv_out("sizes.csv", grouped, source.output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("score", "report"))
    ap.add_argument("--index", type=int, choices=MODELS)
    ap.add_argument(
        "--jobs", type=int, default=1, help="Number of profiles to check concurrently"
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    verify_export()
    if args.op == "score":
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(label, MODELS if args.index is None else (args.index,)))
    if args.index is None:
        report()
