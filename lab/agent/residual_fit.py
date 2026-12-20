"""Fold the predictable part of a correction into byte pairs offline.

Only calibration windows and the original score tables enter these calculations.
No per-request counts from an evaluation corpus are used.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cache"))
import center_fit
import numpy as np
import scipy.sparse as sp
from build import digest, put
from cache_lab import HERE, LAB, TRAIN, json_out
from labels import EXACT, PROFILES

OUT = LAB / "residual"
WINDOWS = "26f3267299b038f6a633ceae9ffb6ba66ebee38fcbccc56b52ea3b2799b6e905"


def scores(i):
    f = LAB / "plain" / f"{PROFILES[i][0]}-plain128.tlp"
    assert digest(f) == json.loads((HERE / "plain_packs.json").read_bytes())[f.name]
    x = np.frombuffer(f.read_bytes(), "u1", offset=8)
    return x[:65536].astype("i4") - 64, x[65536:].view("i1").astype("i4")


def joint(jobs):
    path = TRAIN / "windows.npy"
    assert digest(path) == WINDOWS
    windows = np.load(path, mmap_mode="r")
    assert len(windows) == 95138739

    def encode(w):
        x = (w >> 8).astype("u4")
        pair = x & 65535
        slot = (x * np.uint32(0x9E3779B9)) >> 16
        # Group each pair and its correction slot in contiguous key order.
        packed, counts = np.unique((pair << 16) | slot, return_counts=True)
        return sp.csr_matrix(
            (counts, (packed >> 16, packed & 65535)), shape=(65536, 65536)
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        partial = pool.map(encode, np.array_split(windows, 36))
        counts = sum(partial)
    assert counts.sum() == len(windows)
    return counts


def fit(jobs):
    counts = joint(jobs)
    corrections = np.column_stack([scores(i)[1] for i in EXACT])
    # Expected signed adjustment for each pair, zero for unseen pairs.
    support = np.asarray(counts.sum(axis=1))
    mean = (counts @ corrections) / support.clip(1)
    x = sp.load_npz(center_fit.OUT / "pair.npz")
    h = sp.load_npz(center_fit.OUT / "hash.npz")
    exposure = np.asarray(x.sum(axis=1)).ravel()
    np.testing.assert_array_equal(exposure, np.asarray(h.sum(axis=1)).ravel())
    # Preserve the summed contribution to each calibration group, with
    # shrinkage towards the conditional expectation for rare pairs.
    loss = h @ corrections.astype("i8") - x @ mean
    shift = center_fit.solve(x, exposure, loss, 0.005, cap=24)
    OUT.mkdir(exist_ok=True)
    hashes = {}
    for name, coef in (("mean", mean), ("groups", mean + shift)):
        for i, column in zip(EXACT, coef.T, strict=True):
            slot = OUT / f"{name}-{i}.bin"
            put(slot, column.astype("<f8").tobytes())
            hashes[slot.name] = digest(slot)
    json_out(OUT / "fit.json", {"windows": WINDOWS, "hashes": hashes})
    print(
        int(counts.sum()),
        "calibration windows",
        len(EXACT),
        "profiles",
        counts.nnz,
        "distinct pair and slot combinations",
        flush=True,
    )


def read(name, i):
    path = OUT / f"{name}-{i}.bin"
    pin = json.loads((OUT / "fit.json").read_bytes())
    assert pin["windows"] == WINDOWS and pin["hashes"][path.name] == digest(path)
    return np.fromfile(path, "<f8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    fit(p.parse_args().jobs)
