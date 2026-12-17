"""Add a six-byte correction while keeping every Fast coefficient frozen."""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_fit import hash32, solve, write
from boundary_labels import OUT, PROFILES_USED
from boundary_profiles import OTHER
from command_fit import calibration
from language_fit import aligned_labels, phases
from profiles import PROFILES
from six_fit import SLOTS, contexts, index


def base_rates(blob, words):
    # Match Rust exactly, including the previous rounding and saturation.
    base = np.frombuffer(blob, "u1", 1 << 24)
    context = np.frombuffer(blob, "i1", offset=1 << 24)
    assert len(context) == 1 << 20
    points = base[words & 0xFFFFFF].astype(np.float32) - 64
    points += 2.0 * context[hash32(words) >> 12].astype(np.float32)
    return points / 64


def sums(points, ptr):
    # Empty rows can occur on the second alignment of one-byte texts.
    out = np.add.reduceat(np.append(points, np.float32(0)), ptr[:-1])
    out[np.diff(ptr) == 0] = 0
    return out


def design(ids, selected, ptr, w):
    x = sp.csr_matrix(
        (selected.astype(np.float32), ids.copy(), ptr.copy()),
        shape=(len(ptr) - 1, SLOTS),
    )
    x.eliminate_zeros()
    x.sum_duplicates()
    assert x.sum(dtype=np.float64) == selected.sum()
    x.data *= w.repeat(np.diff(x.indptr))
    return x


def residual_fit(
    data, masks, check, *, base="command", prefix="six", groups=(PROFILES_USED, OTHER)
):
    texts, truth, weights = data
    words, n, ptr = phases(texts)
    longer = contexts(texts, n, ptr)
    del texts
    np.testing.assert_array_equal((longer >> 8).astype(np.uint32), words)
    ids, keep, tags = index(longer, True)
    del longer
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = design(ids, keep, ptr, w)
    penalty = np.full(SLOTS, 1.8, dtype=np.float32)
    print(len(words), x.nnz, flush=True)
    for group in groups:
        init = np.zeros((SLOTS, len(group)), np.float32)
        target = truth[:, group]
        residual = np.vstack([target, target - 1])
        for j, i in enumerate(group):
            name = PROFILES[i][0]
            blob = (OUT / f"{base}-corrected-{name}.bin").read_bytes()
            fixed = base_rates(blob, words)
            residual[:, j] -= sums(fixed, ptr)
            if masks is None:
                continue
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            y, z = aligned_labels(mask, n, ptr)
            chosen = (
                keep if valid.all() else keep & np.tile(valid, 2).repeat(np.diff(ptr))
            )
            sel = ids[chosen]
            sums_by_slot = np.bincount(sel, (y + z - fixed)[chosen], minlength=SLOTS)
            init[:, j] = sums_by_slot / (np.bincount(sel, minlength=SLOTS) + 4)
            del y, z, sel, chosen, sums_by_slot
        coeff = init + solve(x, residual * w[:, None] - x @ init, penalty)
        for i, col in zip(group, coeff.T, strict=True):
            delta = np.clip(np.rint(col * 64), -128, 127).astype("i1")
            packed = np.column_stack((tags, delta.view("u1"))).tobytes()
            write(prefix + "-delta", PROFILES[i][0], packed, check)


def train(check):
    residual_fit(*calibration(), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(cli.parse_args().check)
