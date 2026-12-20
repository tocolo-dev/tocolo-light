"""Fit one conditional residual from the original eight calibration splits.

Each paired-byte score needs a triple lookup and a signed correction. The
upper 20 address bits are the existing four-byte bucket, the low bits come
from its left neighbor. With four extra bits the tables are 16 MiB each.
Only non-rare entries are adjusted. Other entries inherit the old score.
No test, validation, external or protected rows are read here.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab"))
import v3_fit as fit

DATA = fit.DATA_ROOT / "target/lab/boundary"
OUT = ROOT / "target/climb/distilled"
PRIOR = json.loads((ROOT / "lab/machine_parameters.json").read_bytes())
TRIPLES = 1 << 24
BUCKETS = 1 << 20


def load_prior(family):
    raw = (DATA / f"machine-corrected-{family}.bin").read_bytes()
    if (
        len(raw) != TRIPLES + BUCKETS
        or hashlib.sha256(raw).hexdigest() != PRIOR[family]["machine-corrected"]
    ):
        raise ValueError(f"Unexpected calibration for {family}")
    return (
        np.frombuffer(raw, np.uint8, count=TRIPLES),
        np.frombuffer(raw, np.int8, offset=TRIPLES).astype(np.int32) * 2,
    )


def train(ids, bits, check):
    texts, y, weights, _, spans = fit.load_calibration()
    words, lengths, ptr = fit.build_windows_dual(texts)
    print(f"{len(texts):,} calibration rows, {len(words):,} windows", flush=True)
    del texts
    center = (words >> 8).astype(np.uint32)
    h = (center * np.uint32(0x9E3779B9)) >> 12
    triple = center & 0xFFFFFF
    slot = (h << bits) | (words.astype(np.uint32) & ((1 << bits) - 1))
    del words, center
    freq = np.bincount(slot, minlength=BUCKETS << bits)
    active = np.flatnonzero(freq >= 3)
    keep = freq[slot] >= 3
    idx = (np.cumsum(freq >= 3, dtype=np.int32) - 1)[slot]
    idx[~keep] = 0
    del slot
    # Each string contributes two rows, one for each alignment. The
    # second skips the first boundary, so its target has one fewer token.
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = sp.csr_matrix(
        (keep.astype("f4"), idx.copy(), ptr.copy()), shape=(len(ptr) - 1, len(active))
    )
    x.eliminate_zeros()
    x.sum_duplicates()
    x.data *= w.repeat(np.diff(x.indptr))
    initial = np.zeros((x.shape[1], len(ids)), np.float32)
    target = np.zeros((x.shape[0], len(ids)), np.float32)
    priors = {}
    for col, i in enumerate(ids):
        family = fit.PROFILES[i][0]
        base, prior = load_prior(family)
        priors[family] = prior
        score = (base[triple].astype(np.float32) - 64 + prior[h].astype(np.float32)) * (
            1.0 / 64
        )
        summed = np.add.reduceat(np.append(score, np.float32(0)), ptr[:-1])
        summed[np.diff(ptr) == 0] = 0
        target[:, col] = (np.concatenate([y[:, i], y[:, i] - 1]) - summed) * w
        mask, valid = spans(i)
        if valid.any():
            left, right = fit.aligned_labels(mask, lengths, ptr)
            diff = left + right - score
            if not valid.all():
                diff *= np.tile(valid, 2).repeat(np.diff(ptr))
            diff[~keep] = 0
            initial[:, col] = np.bincount(idx, diff, minlength=x.shape[1]) / (
                freq[active] + 5
            )
            del left, right, diff
        print(f"Scored calibration for {family}", flush=True)
    del score, triple, keep, idx, h, freq
    trans = x.T.tocsr()
    col_sq = np.asarray(trans.multiply(trans).sum(axis=1)).ravel()
    residual = target - x @ initial
    penalty = np.full(x.shape[1], 1.8, np.float32)
    coef = initial + fit.solve_cg(
        x, residual, penalty, steps=26, tx=trans, col_sq=col_sq
    )
    OUT.mkdir(parents=True, exist_ok=True)
    for (family, prior), update in zip(priors.items(), coef.T, strict=True):
        table = np.repeat(prior, 1 << bits)
        table[active] += np.rint(update * 64).astype(np.int32)
        raw = np.clip(table, -128, 127).astype("i1").tobytes()
        path = OUT / f"front-{bits}-{family}.bin"
        if check:
            if path.read_bytes() != raw:
                raise ValueError(f"Parameters changed for {family}")
        else:
            path.write_bytes(raw)
        print(path.name, hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=(2, 3, 4, 5), default=4)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("profiles", type=int, nargs="*")
    args = parser.parse_args()
    ids = tuple(args.profiles or fit.EXACT)
    if not __debug__ or len(set(ids)) != len(ids) or not set(ids) <= set(fit.EXACT):
        parser.error("Use checks and distinct, independently labeled profiles.")
    train(ids, args.bits, args.check)
