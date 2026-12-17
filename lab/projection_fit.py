"""Can one untagged integer lookup use parts of both neighbors of a pair?"""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_fit import solve, write
from boundary_labels import OUT
from delta_fit import sums
from energy import digest
from language_fit import aligned_labels, phases
from machine_fit import data
from profiles import PROFILES
from quad_benchmark import check_frozen
from world_benchmark import REPRESENTATIVE

# Lose S low bits of the preceding byte, keep R bits of the following one.
# The low variant extracts one contiguous field from the little-endian word.
# The high variant keeps the most significant bits of the following byte.
LAYOUTS = {
    "low22": (2, 2, False),
    "low33": (3, 3, False),
    "high22": (2, 2, True),
    "low02": (0, 2, False),
    "high02": (0, 2, True),
}
MASK = (1 << 24) - 1


def address(x, drop, take, high):
    prefix = (x & MASK) >> drop
    following = x >> 24
    if high:
        return (prefix << take) | (following >> (8 - take))
    return prefix | ((following & ((1 << take) - 1)) << (24 - drop))


def merge(direct, counts, drop):
    """Average over indistinguishable preceding bytes.

    Use their frequencies in calibration. For unseen prefixes keep the
    mean of their Direct backoffs. All returned values are in 64ths.
    """
    if not drop:
        return direct.astype(np.float32)
    shape = (-1, 1 << drop)
    base = direct.reshape(shape)
    freq = counts.reshape(shape)
    mass = freq.sum(axis=1)
    out = base.mean(axis=1, dtype=np.float32)
    return np.divide((base * freq).sum(axis=1), mass, out=out, where=mass > 0)


def matrix(ids, ptr, weights, width):
    x = sp.csr_matrix(
        (np.ones(len(ids), np.float32), ids.copy(), ptr.copy()),
        shape=(len(ptr) - 1, width),
    )
    x.sum_duplicates()
    assert x.sum(dtype=np.float64) == len(ids)
    x.data *= weights.repeat(np.diff(x.indptr))
    return x


def encode(base, keys, adjustment, take, high):
    # The entire adjustment is folded into a single byte before inference.
    # All suffixes of a projected prefix have the same initial estimate.
    block = 1 << take
    q = np.rint(base).astype(np.uint8)
    out = q.repeat(block) if high else np.tile(q, block)
    p = keys >> take if high else keys & (len(q) - 1)
    out[keys] = np.clip(np.rint(base[p] + 64 * adjustment), 0, 255).astype("u1")
    return out.tobytes()


def train(layout, check):
    saved = check_frozen()
    drop, take, high = LAYOUTS[layout]
    (texts, truth, weights), masks = data()
    words, n, ptr = phases(texts)
    del texts
    key = address(words, drop, take, high)
    assert int(key.max()) < 1 << (24 + take - drop)
    active, ids = np.unique(key, return_inverse=True)
    del key
    ids = ids.astype(np.int32)
    prefix = (words & MASK) >> drop
    counts = np.bincount(words & MASK, minlength=1 << 24) if drop else None
    del words
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = matrix(ids, ptr, w, len(active))
    print(layout, len(n), x.shape, x.nnz, flush=True)
    group = REPRESENTATIVE
    init = np.zeros((len(active), len(group)), np.float32)
    goal = truth[:, group]
    residual = np.vstack([goal, goal - 1])
    bases = {}
    for j, i in enumerate(group):
        family = PROFILES[i][0]
        source = OUT / f"quick-direct-{family}.bin"
        assert digest(source) == saved["parameters"][family]["quick-direct"]
        base = merge(np.fromfile(source, "u1"), counts, drop)
        bases[i] = base
        fixed = (base[prefix] - 64) / 64
        residual[:, j] -= sums(fixed, ptr)
        mask, valid = masks(i, n, truth[:, i])
        if valid.any():
            a, b = aligned_labels(mask, n, ptr)
            delta = a + b - fixed
            keys = ids
            if not valid.all():
                ok = np.tile(valid, 2).repeat(np.diff(ptr))
                keys, delta = ids[ok], delta[ok]
            init[:, j] = np.bincount(keys, delta, minlength=len(active)) / (
                np.bincount(keys, minlength=len(active)) + 4
            )
            del a, b, delta, keys
        del mask, fixed
    penalty = np.full(len(active), 1.8, dtype=np.float32)
    coeff = init + solve(x, residual * w[:, None] - x @ init, penalty)
    for i, col in zip(group, coeff.T, strict=True):
        blob = encode(bases[i], active, col, take, high)
        assert len(blob) == 1 << (24 + take - drop)
        write("view-" + layout, PROFILES[i][0], blob, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=tuple(LAYOUTS))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    for layout in args.tasks:
        train(layout, args.check)
