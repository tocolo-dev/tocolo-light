"""Fit a single context adjustment for two adjacent pairs of bytes."""

import argparse

import numpy as np
from boundary_fit import solve, write
from boundary_labels import OUT
from delta_fit import base_rates, design, sums
from language_fit import aligned_labels, phases
from profiles import PROFILES
from six_fit import SLOTS, index
from stencil_fit import OTHER, PILOT
from technical_fit import data

NAMES = ("plain", "tag", "direct")


def combine(words, ptr):
    # Group pairs within each alignment of each row, including a final
    # single pair for lengths congruent to 1 or 2 modulo 4. In abcdef the
    # pair words are abcd and cdef. The four central bytes are scored once.
    count = np.diff(ptr)
    q = np.zeros_like(ptr)
    np.cumsum((count + 1) // 2, out=q[1:])
    first = (ptr[:-1] - 2 * q[:-1]).repeat(np.diff(q))
    first += 2 * np.arange(q[-1], dtype=np.int32)
    right = first + 1
    end = q[1:][count % 2 == 1] - 1
    right[end] = len(words)
    tail = np.append(words, np.uint32(0xFFFFFFFF))[right].astype(np.uint64)
    # Keep the first word intact even if there is no second pair.
    wide = words[first].astype(np.uint64) | ((tail >> 16) << 32)
    np.testing.assert_array_equal(wide.astype(np.uint32), words[first])
    return wide, q, first


def fit(name, group, dataset, check):
    words, n, ptr, truth, weights, masks, wide, rows, first = dataset
    ids, active, tags = index(wide, name != "plain")
    if active is None:
        active = np.ones(len(ids), bool)
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = design(ids, active, rows, w)
    penalty = np.full(SLOTS, 1.8, dtype=np.float32)
    print(name, len(ids), int(active.sum()), x.nnz, flush=True)
    target = truth[:, group]
    residual = np.vstack([target, target - 1])
    init = np.zeros((SLOTS, len(group)), np.float32)
    for j, i in enumerate(group):
        family = PROFILES[i][0]
        if name == "direct":
            raw = np.fromfile(OUT / f"command-direct-{family}.bin", "u1")
            fixed = (raw[words & 0xFFFFFF].astype(np.float32) - 64) / 64
        else:
            raw = (OUT / f"technical-corrected-{family}.bin").read_bytes()
            fixed = base_rates(raw, words)
        residual[:, j] -= sums(fixed, ptr)
        mask, valid = masks(i, n, truth[:, i])
        if not valid.any():
            continue
        y, z = aligned_labels(mask, n, ptr)
        delta = np.add.reduceat(y + z - fixed, first)
        use = active
        if not valid.all():
            use = use & np.tile(valid, 2).repeat(np.diff(rows))
        keys = ids[use]
        init[:, j] = np.bincount(keys, delta[use], minlength=SLOTS) / (
            np.bincount(keys, minlength=SLOTS) + 4
        )
        del y, z, mask, delta, use, keys
    coeff = init + solve(x, residual * w[:, None] - x @ init, penalty)
    for i, col in zip(group, coeff.T, strict=True):
        fix = np.clip(np.rint(col * 64), -128, 127).astype("i1")
        payload = fix if tags is None else np.column_stack((tags, fix.view("u1")))
        write("block-" + name, PROFILES[i][0], payload.tobytes(), check)


def prepare():
    (texts, truth, weights), masks = data()
    words, n, ptr = phases(texts)
    return words, n, ptr, truth, weights, masks, *combine(words, ptr)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=NAMES)
    cli.add_argument("--group", choices=("pilot", "rest", "all"), default="pilot")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    inputs = prepare()
    for task in args.tasks:
        if args.group != "rest":
            fit(task, PILOT, inputs, args.check)
        if args.group != "pilot":
            fit(task, OTHER, inputs, args.check)
