"""Learn two outputs per address. Pack a context test with both possible answers."""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_count import EXACT
from boundary_fit import hash32, solve, write
from boundary_labels import OUT, PROFILES_USED
from boundary_profiles import OTHER
from command_fit import calibration
from delta_fit import base_rates, sums
from language_fit import aligned_labels, phases
from profiles import PROFILES
from six_fit import contexts

TRI = 1 << 24
FOUR = 1 << 20


def split(words, edges, kind):
    """Choose one common suffix or edge pair per slot, breaking ties by value."""
    if kind == "suffix":
        # bcd indexes a dense table. e chooses between its two scores.
        loc = words & 0xFFFFFF
        sign = words >> 24
    else:
        assert kind == "fold" and edges is not None
        # bcde indexes the usual four-byte hash. a and f choose the score.
        loc = hash32(words) >> 12
        sign = ((edges & 255) | ((edges >> 32) & 0xFF00)).astype(np.uint32)
    key = (loc.astype(np.uint64) << 16) | sign
    values, freq = np.unique(key, return_counts=True)
    del key
    slots, ptr = np.unique(loc, return_inverse=True)
    ptr = ptr.astype(np.int32)
    assert len(slots) and np.array_equal(slots[ptr], loc)
    position = np.searchsorted(slots, values >> 16)
    best = np.zeros(len(slots), dtype=np.uint64)
    np.maximum.at(best, position, (freq.astype(np.uint64) << 16) | (values & 65535))
    tags = best.astype(np.uint16)
    match = (sign == tags[ptr]).astype(np.int32)
    return slots, tags, 2 * ptr + match


def pack(kind, prev, active, tags, coeff):
    # Each slot stores two complete outputs and a one- or two-byte equality test.
    # Leave both choices equal to the previous rate on unobserved contexts.
    if kind == "suffix":
        base = np.frombuffer(prev, "u1")
        assert len(base) == TRI and tags.max() <= 255
        lo, hi = 0, 255
    else:
        base = np.frombuffer(prev, "i1", offset=TRI).astype(np.int16) * 2
        assert len(base) == FOUR
        lo, hi = -128, 127
    scores = np.rint(coeff.reshape((-1, 2)) * 64) + base[active, None]
    entries = np.empty((len(base), 4), "u1")
    entries[:, :2] = 0
    entries[:, 2:] = np.clip(base, lo, hi).astype("u1")[:, None]
    entries[active, :2] = tags.astype("<u2").view("u1").reshape(-1, 2)
    entries[active, 2:] = np.clip(scores, lo, hi).astype("u1")
    return entries.tobytes()


def features(idx, ptr, count, w):
    x = sp.csr_matrix(
        (np.ones(len(idx), "f4"), idx.copy(), ptr.copy()),
        shape=(len(ptr) - 1, 2 * count),
    )
    x.sum_duplicates()
    assert x.sum(dtype=np.float64) == len(idx)
    x.data *= w.repeat(np.diff(x.indptr))
    return x


def train(kind, check):
    (texts, truth, weights), masks = calibration()
    words, n, ptr = phases(texts)
    longer = contexts(texts, n, ptr) if kind == "fold" else None
    active, tags, idx = split(words, longer, kind)
    del texts, longer
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = features(idx, ptr, len(active), w)
    penalty = np.full(x.shape[1], 1.8, np.float32)
    print(kind, len(words), len(active), int((idx & 1).sum()), flush=True)
    source = "corrected" if kind == "fold" else "direct"
    for group in (PROFILES_USED, OTHER):
        init = np.zeros((x.shape[1], len(group)), np.float32)
        target = truth[:, group]
        residual = np.vstack([target, target - 1])
        previous = {}
        for j, i in enumerate(group):
            p = OUT / f"command-{source}-{PROFILES[i][0]}.bin"
            prev = previous[i] = p.read_bytes()
            if kind == "fold":
                fixed = base_rates(prev, words)
            else:
                base = np.frombuffer(prev, "u1")
                fixed = (base[words & 0xFFFFFF].astype(np.float32) - 64) / 64
            residual[:, j] -= sums(fixed, ptr)
            spans, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            y, z = aligned_labels(spans, n, ptr)
            error = y + z - fixed
            use = idx
            if not valid.all():
                good = np.tile(valid, 2).repeat(np.diff(ptr))
                use, error = idx[good], error[good]
            init[:, j] = np.bincount(use, error, minlength=len(penalty)) / (
                np.bincount(use, minlength=len(penalty)) + 4
            )
            del fixed, spans, y, z, error, use
        coeff = init + solve(x, residual * w[:, None] - x @ init, penalty)
        for i, row in zip(group, coeff.T, strict=True):
            raw = pack(kind, previous[i], active, tags, row)
            write(kind, PROFILES[i][0], raw, check)
    assert set(PROFILES_USED + OTHER) == set(EXACT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("suffix", "fold"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        train(task, args.check)
