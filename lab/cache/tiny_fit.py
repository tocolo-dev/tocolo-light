"""Fit compact byte-context alternatives on the allowed calibration windows."""

import argparse
import hashlib
import sys

import numpy as np
import scipy.sparse as sp
from build import put
from cache_lab import LAB, PROJECT, TRAIN, json_out

sys.path.insert(0, str(PROJECT / "lab"))
import v3_fit as fit
from neighborhood import load_prior

WEIGHTS = LAB / "scores"


def coarse(b):
    if b == 255:
        return 0
    if b == 32:
        return 1
    if 97 <= b <= 122:
        return 2
    if 65 <= b <= 90:
        return 3
    if 48 <= b <= 57:
        return 4
    if b < 32:
        return 5
    if b in b",.;:!?":
        return 6
    if b in b"'\"":
        return 7
    if b < 128:
        return 8
    if b < 192:
        return 9
    if b < 208:
        return 10
    if b < 224:
        return 11
    if b < 227:
        return 12
    if b < 234:
        return 13
    if b < 240:
        return 14
    return 15


def fine(b):
    if b == 255:
        return 0
    if b == 32:
        return 1
    if 97 <= b <= 122:
        return 2 + b - 97
    if 65 <= b <= 90:
        return 28
    if 48 <= b <= 57:
        return 29
    if b < 32:
        return 30 if b == 10 else 31
    if b >= 240:
        return 63
    if b >= 224:
        return min(62, 53 + b - 224)
    if b >= 192:
        return 45 + (b - 192) // 4
    if b >= 128:
        return 37 + (b - 128) // 8
    if b in b",.;:!?":
        return 32
    if b in b"'\"":
        return 33
    if b in b"[](){}":
        return 34
    if b in b"_-/":
        return 35
    return 36


SMALL = np.array([coarse(i) for i in range(256)], dtype="u1")
FINE = np.array([fine(i) for i in range(256)], dtype="u1")
ALL = np.arange(65536)
FALLBACK = SMALL[ALL & 255].astype(np.int32) * 16 + SMALL[ALL >> 8]


def pair_ids(x, bits):
    """Keep the most common pairs intact. Rare pairs share a class pair."""
    a = np.bincount(x & 65535, minlength=65536)
    order = np.argsort(-a, kind="stable")[: (1 << bits) - 256]
    ids = FALLBACK.astype("<u2")
    ids[order] = np.arange(len(order)) + 256
    return ids


def coefficient(features, x, kind, size, win):
    if kind == "p":
        assert size == 16
        return x & 65535
    if kind == "l":
        # Keep the full preceding byte and fold the high bit of the next.
        assert size == 15
        return x & 32767
    if kind == "c":
        assert size == 16
        return (x >> 8) & 65535
    if kind in ("u", "v"):
        assert size == 14
        z = x if kind == "u" else x >> 8
        return (z & 127) | ((z >> 1) & 0x3F80)
    if kind == "g":
        assert size == 15
        return (x & 31) | ((x >> 3) & 0x3E0) | ((x >> 6) & 0x7C00)
    if kind == "k":
        assert size == 18
        features.append(FINE.tobytes())
        return (
            (FINE[x & 255].astype("u4") << 12)
            | (FINE[(x >> 8) & 255].astype("u4") << 6)
            | FINE[(x >> 16) & 255]
        )
    if kind == "m":
        assert size % 2 == 0
        b = size // 2
        ids = pair_ids(x, b)
        features.append(ids.tobytes())
        return (ids[x & 65535].astype("u4") << b) + ids[x >> 16]
    if kind == "t":
        ids = pair_ids(x, size - 6)
        features.extend((ids.tobytes(), FINE.tobytes()))
        return (ids[(x >> 8) & 65535].astype("u4") << 6) + FINE[x & 255]
    if kind == "h":
        return (x * np.uint32(0x9E3779B9)) >> (32 - size)
    if kind == "r":
        return ((x & 0xFFFFFF) * np.uint32(0x9E3779B9)) >> (32 - size)
    if kind in ("d", "f"):
        mask = (1 << (40 if kind == "d" else 48)) - 1
        return (((win & mask) * np.uint64(0x9E3779B97F4A7C15)) >> (64 - size)).astype(
            "u4"
        )
    if kind == "z":
        r = (x * np.uint32(0x9E3779B9)) >> (32 - (size - 3))
        return (r << 3) | (win.astype("u4") & 7)
    raise ValueError(kind)


def row_starts(i, x, subset):
    path = TRAIN / f"starts-{i}.npy"
    if path.is_file():
        starts = np.load(path, mmap_mode="r")[subset].astype("f4")
        bad = starts == 255
        if not bad.any():
            return starts
    else:
        starts = np.empty(len(x), dtype="f4")
        bad = slice(None)
    # Rows with totals but no aligned starts only need a calibration-only prior.
    base, corr = load_prior(fit.PROFILES[i][0])
    partial = x[bad]
    h = (partial * np.uint32(0x9E3779B9)) >> 12
    starts[bad] = (base[partial & 0xFFFFFF].astype("f4") - 64 + corr[h]) / 64
    return starts


def dataset(stride, ids, short_ascii=False):
    raw = np.load(TRAIN / "targets.npz")
    y, w, ptr = raw["y"][:, ids], raw["w"], raw["ptr"]
    assert y.shape[0] == 894014
    select = slice(None)
    if stride > 1 or short_ascii:
        keep = (np.arange(len(y)) % stride) == 0
        if short_ascii:
            wide = np.load(TRAIN / "windows.npy", mmap_mode="r")
            hi = (wide & 0x800000) != 0
            any_hi = np.logical_or.reduceat(np.r_[hi, False], ptr[:-1])
            any_hi[np.diff(ptr) == 0] = False
            keep &= ~np.any(any_hi.reshape(2, -1), axis=0)
            keep &= raw["lengths"] <= 128
            del wide, hi
        select = np.tile(keep, 2).repeat(np.diff(ptr))
        ptr = np.r_[np.int32(0), np.diff(ptr)[np.tile(keep, 2)].cumsum(dtype="i4")]
        y, w = y[keep], w[keep]
    win = np.load(TRAIN / "windows.npy", mmap_mode="r")[select]
    x = (win >> 8).astype(np.uint32)
    w = np.tile(w, 2) * np.float32(2**-0.5)
    total = np.vstack((y, y - 1)) * w[:, None]
    print("fit windows", len(x), "targets", total.shape, flush=True)
    starts = np.array([row_starts(i, x, select) for i in ids])
    return ptr, x, starts, w, total, win


class AlignedLoss:
    """Give short strings credit for errors that cancel across alignments."""

    def __init__(self, design, lengths, agreement):
        self.design = design
        self.factor = np.where(lengths <= 128, (1 - agreement) * 0.5, 0).astype("f4")[
            :, None
        ]

    def mix(self, residual):
        n = len(self.factor)
        delta = self.factor * (residual[:n] - residual[n:])
        residual[:n] -= delta
        residual[n:] += delta
        return residual

    def __matmul__(self, x):
        return self.mix(self.design @ x)


def train(spec, rows, ids, steps, penalty, folder, agreement=1.0):
    ptr, x, starts, w, target, win = rows
    features = []
    locations, tables, cols = [], [], 0
    residual = starts.copy()
    for op in spec.split("+"):
        kind, size = op[:1], int(op[1:])
        ix = coefficient(features, x, kind, size, win)
        n = 1 << size
        assert ix.max() < n
        count = np.bincount(ix, minlength=n)
        first = not locations
        if first:
            smooth = 0.6
            mean = np.full((n, len(ids)), 0.60, np.float32)
            if kind in ("p", "c"):
                grouped = np.bincount(FALLBACK, count, minlength=256)
                for j, rs in enumerate(residual):
                    mass = np.bincount(
                        FALLBACK, np.bincount(ix, rs, minlength=n), minlength=256
                    )
                    mean[:, j] = ((mass + 0.6) / (grouped + 1))[FALLBACK]
        else:
            mean = np.zeros((n, len(ids)), np.float32)
            smooth = 20.0 if kind in ("h", "r") else 3.0
        for j, rs in enumerate(residual):
            mean[:, j] = (np.bincount(ix, rs, minlength=n) + smooth * mean[:, j]) / (
                count + smooth
            )
            rs -= mean[ix, j]
        tables.append(mean)
        locations.append(ix.astype("i4") + cols)
        cols += n
        print(spec, op, "active", np.count_nonzero(count), flush=True)
    del residual, ix
    index = np.stack(locations, axis=1).ravel() if len(locations) > 1 else locations[0]
    edges = ptr * len(locations)
    del locations
    coef = np.vstack(tables)
    if steps:
        design = sp.csr_matrix(
            (np.ones(len(index), "f4"), index, edges), shape=(len(edges) - 1, cols)
        )
        del index
        design.sum_duplicates()
        design.data *= w.repeat(np.diff(design.indptr))
        loss = target - design @ coef
        print("before", spec, np.mean(abs(loss), axis=0), design.nnz, flush=True)
        post = design.T.tocsr()
        model = design
        if agreement != 1.0:
            lengths = np.diff(ptr)
            half = len(lengths) // 2
            model = AlignedLoss(design, lengths[:half] + lengths[half:], agreement)
            loss = model.mix(loss)
        coef += fit.solve_cg(
            model, loss, np.full(cols, penalty, np.float32), steps=steps, tx=post
        )
        del model, post
        print("after", spec, np.mean(abs(target - design @ coef), axis=0), flush=True)
        del design, loss
    for j, i in enumerate(ids):
        base = len(tables[0])
        quant = np.rint(coef[:, j] * 64).astype(np.int32)
        quant[:base] += 64
        quant[base:] += 128
        scale = np.clip(quant, 0, 255).astype("u1")
        data = b"".join(features) + scale.tobytes()
        put(folder / f"{spec}-{i}.bin", data)
        print(
            "exported",
            spec,
            i,
            len(data),
            hashlib.sha256(data).hexdigest()[:12],
            flush=True,
        )
    json_out(
        folder / f"{spec}-fit.json",
        {
            "steps": steps,
            "penalty": penalty,
            "n": len(target) // 2,
            "agreement": agreement,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--ids", type=int, nargs="+", default=[0])
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--penalty", type=float, default=1.8)
    ap.add_argument("--agreement", type=float, default=1.0)
    ap.add_argument("--short-ascii", action="store_true")
    args = ap.parse_args()
    if not __debug__ or not set(args.ids) <= set(fit.EXACT):
        raise ValueError("Require checks and independently labeled families")
    dataset_rows = dataset(args.stride, args.ids, args.short_ascii)
    for key in args.specs:
        train(
            key,
            dataset_rows,
            args.ids,
            args.steps,
            args.penalty,
            WEIGHTS / args.folder,
            args.agreement,
        )
