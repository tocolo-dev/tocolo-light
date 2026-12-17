"""A paired test of extra synthetic calibration for numerical and structured text."""

import argparse

import numpy as np
import technical_fit
from block_fit import combine
from boundary_fit import solve, write
from boundary_labels import OUT
from delta_fit import base_rates, design, residual_fit, sums
from language_fit import Calibration, aligned_labels, dual, extend, phases, spans
from machine_pins import SOURCE, pinned
from profiles import PROFILES
from six_fit import SLOTS, index
from stencil_fit import OTHER, PILOT

MACHINE = Calibration(SOURCE, OUT / "machine", pinned(SOURCE), "machine")


def data():
    return extend(*technical_fit.data(), MACHINE)


def blocks(check, *, anchor=False):
    # Reproduce the prior six-family block fit first, then change the
    # training mix and the primary scores together. Work in the same groups.
    if anchor:
        (texts, truth, weights), masks = technical_fit.data()
        base, dest = "technical-corrected", "block-tag"
    else:
        (texts, truth, weights), masks = data()
        base, dest = "machine-corrected", "machine-block"
    words, n, ptr = phases(texts)
    wide, rows, first = combine(words, ptr)
    ids, active, tags = index(wide, True)
    del wide
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x = design(ids, active, rows, w)
    penalty = np.full(SLOTS, 1.8, dtype=np.float32)
    for group in (PILOT,) if anchor else (PILOT, OTHER):
        target = truth[:, group]
        residual = np.vstack([target, target - 1])
        init = np.zeros((SLOTS, len(group)), np.float32)
        for j, i in enumerate(group):
            raw = (OUT / f"{base}-{PROFILES[i][0]}.bin").read_bytes()
            fixed = base_rates(raw, words)
            residual[:, j] -= sums(fixed, ptr)
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            y, z = aligned_labels(mask, n, ptr)
            delta = np.add.reduceat(y + z - fixed, first)
            use = (
                active
                if valid.all()
                else active & np.tile(valid, 2).repeat(np.diff(rows))
            )
            keys = ids[use]
            init[:, j] = np.bincount(keys, delta[use], minlength=SLOTS) / (
                np.bincount(keys, minlength=SLOTS) + 4
            )
            del y, z, mask, delta, use, keys
        coeff = init + solve(x, residual * w[:, None] - x @ init, penalty)
        for i, col in zip(group, coeff.T, strict=True):
            values = np.clip(np.rint(col * 64), -128, 127).astype("i1")
            payload = np.column_stack((tags, values.view("u1"))).tobytes()
            write(dest, PROFILES[i][0], payload, check or anchor)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("spans", "fast", "balanced", "extra", "anchor", "blocks"),
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        if task == "spans":
            if args.check:
                raise ValueError(
                    "Generate the training spans before checking the tables"
                )
            spans(MACHINE)
        elif task == "fast":
            dual(*data(), args.check, True, prefix="machine")
        elif task == "balanced":
            residual_fit(*data(), args.check, base="machine", prefix="machine")
        elif task in ("anchor", "blocks"):
            blocks(args.check, anchor=task == "anchor")
        else:
            residual_fit(*data(), args.check, base="technical", prefix="machine-only")
