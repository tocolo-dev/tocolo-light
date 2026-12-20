"""Fit two adjacent pair lookups and one correction per four covered bytes.

Use only the eight approved calibration splits. Each design is fitted against
the residual count on the covered interior after the original Compact edges.
No text from a timing or accuracy panel is loaded here.
"""

import argparse

import numpy as np
import scipy.sparse as sp
from build import put
from cache_lab import LAB, TRAIN, json_out
from tiny_fit import FALLBACK, fit, row_starts

DEST = LAB / "quartets"
MAGIC = np.uint64(0x9E3779B97F4A7C15)


def signed(i, w):
    buf = np.fromfile(LAB / f"scores/ranked/p16+d20-{i}.bin", dtype="u1")
    slot = ((w & 0xFFFFFFFFFF) * MAGIC) >> 44
    return (buf[(w >> 8) & 65535].astype("f4") + buf[(1 << 16) + slot] - 192) / 64


def prepare(ids, stride):
    data = np.load(TRAIN / "targets.npz")
    base = np.load(TRAIN / "windows.npy", mmap_mode="r")
    n = data["lengths"]
    use = np.flatnonzero(n > 128)[::stride]
    ptr = data["ptr"]
    y = data["y"][use][:, ids]
    weight = data["w"][use]
    # Use both phases of the two-byte aligned traversal for 32-byte blocks.
    # The remaining pairs at the actual ends retain Compact's old estimates.
    first, last = ptr[use], ptr[use + 1]
    a, b = (last - first - 3) // 2, (last - first - 4) // 2
    lengths = np.r_[a, b]
    indptr = np.r_[np.int32(0), lengths.cumsum(dtype="i4")]
    flat = np.r_[first, first + 1]
    indexes = np.repeat(flat - 2 * indptr[:-1], lengths) + 2 * np.arange(
        indptr[-1], dtype="i4"
    )
    np.testing.assert_array_equal(indexes[indptr[:-1]], flat)
    ends = flat + lengths * 2
    np.testing.assert_array_equal(indexes[indptr[1:] - 1], ends - 2)
    guard = np.r_[last, last] - ends
    assert np.all((guard == 3) | (guard == 4))
    w = base[indexes]
    # A long-path window spans [-2,+3]. Adjacent windows overlap by four.
    np.testing.assert_array_equal(w >> 16, base[indexes + 1] & 0xFFFFFFFF)
    target = np.vstack((y, y))
    starts = np.empty((len(ids), 2 * len(w)), "f4")
    for j, i in enumerate(ids):
        edges = np.zeros(len(lengths), "f4")
        edges[len(first) :] = signed(i, base[first])
        for t in range(4):
            edges += np.where(
                guard > t, signed(i, base[np.minimum(ends + t, len(base) - 1)]), 0
            )
        target[:, j] -= edges
        for step in (0, 1):
            sub = indexes + step
            starts[j, step::2] = row_starts(i, (base[sub] >> 8).astype("u4"), sub)
    loc = np.empty(len(w) * 2, "i4")
    loc[0::2] = (w >> 8) & 65535
    loc[1::2] = (w >> 24) & 65535
    freq = np.bincount(loc, minlength=65536)
    combined = np.bincount(FALLBACK, freq, minlength=256)
    pair = np.empty((65536, len(ids)), "f4")
    residual = []
    for j, t in enumerate(starts):
        mass = np.bincount(loc, t, minlength=65536)
        prior = (np.bincount(FALLBACK, mass, minlength=256) + 0.6) / (combined + 1.0)
        pair[:, j] = (mass + 0.6 * prior[FALLBACK]) / (freq + 0.6)
        residual.append((t - pair[loc, j]).reshape(-1, 2).sum(axis=1))
    print("training texts", len(use), "positions", len(w), flush=True)
    return (
        w,
        loc,
        indptr,
        pair,
        np.array(residual),
        target,
        np.tile(weight, 2) * np.float32(0.5**0.5),
    )


def address(k, w, bits):
    if k in ("a", "b"):
        x = (w >> (8 if k == "a" else 16)).astype("u4")
        return (x * np.uint32(0x9E3779B9)) >> (32 - bits)
    if k == "c":
        return ((w * MAGIC) >> (64 - bits)).astype("i4")
    if k == "d":
        return (((w >> 8) * MAGIC) >> (64 - bits)).astype("i4")
    raise ValueError(k)


def train(name, spec, ids, rows, steps):
    w, loc, ptr, pair, err, y, weights = rows
    bits = int(spec[1:])
    extra = address(spec[0], w, bits)
    size = 1 << bits
    freq = np.bincount(extra, minlength=size)
    coef = np.zeros((65536 + size, len(ids)), "f4")
    coef[:65536] = pair
    for j, t in enumerate(err):
        coef[65536:, j] = np.bincount(extra, t, minlength=size) / (freq + 6)
    indexes = np.empty((len(w), 3), "i4")
    indexes[:, :2] = loc.reshape(-1, 2)
    indexes[:, 2] = extra + 65536
    x = sp.csr_matrix(
        (np.ones(indexes.size, "f4"), indexes.ravel(), ptr * 3),
        shape=(len(ptr) - 1, len(coef)),
    )
    x.sum_duplicates()
    x.data *= weights.repeat(np.diff(x.indptr))
    target = y * weights[:, None]
    loss = target - x @ coef
    coef += fit.solve_cg(x, loss, np.full(len(coef), 1.8, "f4"), steps=steps)
    print(spec, "train abs", np.mean(abs(target - x @ coef), axis=0), flush=True)
    quant = np.rint(coef * 64).astype("i4")
    quant[:65536] += 64
    quant[65536:] += 128
    tables = np.clip(quant, 0, 255).astype("u1")
    tables[65536:] ^= 128
    for j, i in enumerate(ids):
        put(DEST / name / f"{spec}-{i}.bin", tables[:, j].tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("keys", nargs="+")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--ids", type=int, nargs="+", default=[0, 8])
    if not __debug__:
        raise RuntimeError("Use checks")
    a = p.parse_args()
    assert set(a.ids) <= set(fit.EXACT) and a.stride >= 1
    rows = prepare(a.ids, a.stride)
    for spec in a.keys:
        train(a.folder, spec, a.ids, rows, a.steps)
    json_out(DEST / a.folder / ("fit-" + str(a.ids[0]) + ".json"), vars(a))
