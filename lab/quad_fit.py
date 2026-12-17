"""Refit Direct, Stride and Patch together with two new four-byte scorers."""

import argparse

import four_fit
import numpy as np
import scipy.sparse as sp
import stride_fit
from boundary_fit import solve, write
from boundary_labels import PROFILES_USED
from boundary_profiles import OTHER
from delta_fit import design
from language_fit import dual
from machine_fit import data
from profiles import PROFILES
from six_fit import SLOTS, index
from stride_fit import START

TASKS = ("stride", "direct", "patch", "flank", "quad")


def contexts(words, ptr):
    """Previous byte, four central bytes, next byte. Only pad real ends."""
    left = np.roll(words, 1) >> 24
    right = np.roll(words, -1) & 255
    left[ptr[:-1]] = 255
    right[ptr[1:] - 1] = 255
    return (
        left.astype(np.uint64)
        | (words.astype(np.uint64) << 8)
        | (right.astype(np.uint64) << 40)
    )


def four(name, check):
    # Patch uses the existing four-byte fit. Flank replaces its hash
    # with a six-byte correction. Quad keeps both corrections.
    (texts, truth, weights), masks = data()
    layout = four_fit.LAYOUTS["mini" if name == "flank" else "patch"]
    words, n, ptr = four_fit.blocks(texts)
    x, keys, widths, active = four_fit.matrix(layout, words, ptr)
    penalty = np.repeat(
        np.array([0.6, 0.9, 0.6, 1.2, 1.5][: len(keys)], np.float32), widths
    )
    x.data *= weights.repeat(np.diff(x.indptr))
    base = x.shape[1]
    tagged = name != "patch"
    if tagged:
        ids, keep, tags = index(contexts(words, ptr), True)
        extra = design(ids, keep, ptr, weights)
        x = sp.hstack((x, extra), format="csr")
        del extra
        penalty = np.concatenate((penalty, np.full(SLOTS, 1.8, dtype=np.float32)))
    print(name, len(texts), x.shape, x.nnz, flush=True)
    for group in (PROFILES_USED, OTHER):
        initial = np.zeros((x.shape[1], len(group)), dtype=np.float32)
        for j, i in enumerate(group):
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            starts = four_fit.labels(mask, n, ptr)
            total = np.add.reduceat(sum(starts), ptr[:-1]) + START
            np.testing.assert_array_equal(total[valid], truth[valid, i])
            ok = None if valid.all() else valid.repeat(np.diff(ptr))
            current = keys
            if ok is not None:
                starts = tuple(v[ok] for v in starts)
                current = [k[ok] for k in keys]
            anchor = four_fit.anchor(current, widths, starts)
            initial[:base, j] = anchor
            if tagged:
                price = sum(
                    row[k]
                    for row, k in zip(
                        np.split(anchor, np.cumsum(widths)[:-1]), current, strict=True
                    )
                )
                hit = keep if ok is None else keep[ok]
                key = ids[keep if ok is None else (ok & keep)]
                gap = (sum(starts) - price)[hit]
                initial[base:, j] = np.bincount(key, gap, minlength=SLOTS) / (
                    np.bincount(key, minlength=SLOTS) + 4
                )
                del gap, price, key, hit
            del mask, starts, current, anchor
        y = (truth[:, group] - START) * weights[:, None]
        coeff = initial + solve(x, y - x @ initial, penalty)
        for i, col in zip(group, coeff.T, strict=True):
            raw = four_fit.quantize(layout, col[:base], active, widths)
            if tagged:
                delta = np.clip(np.rint(col[base:] * 64), -128, 127).astype("i1")
                raw += np.column_stack((tags, delta.view("u1"))).tobytes()
            write("quick-" + name, PROFILES[i][0], raw, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=TASKS)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        if task == "stride":
            training, labels = data()
            stride_fit.train(
                args.check, data=training, source=labels, name="quick-stride"
            )
        elif task == "direct":
            dual(*data(), args.check, False, prefix="quick")
        else:
            four(task, args.check)
