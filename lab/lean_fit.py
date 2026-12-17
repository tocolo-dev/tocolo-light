"""Revisit one lookup and learn three or five lookups per four input bytes jointly."""

import argparse

import numpy as np
import stride_fit
from block_fit import combine
from boundary_fit import (
    COARSE,
    GROUPS,
    MODELS,
    PAIR_COUNT,
    features,
    prior,
    solve,
    write,
)
from language_fit import aligned_labels, dual, phases
from profiles import PROFILES
from six_fit import SLOTS, expanded, index, pack
from stencil_fit import OTHER, PILOT
from technical_fit import data

TASKS = ("direct", "stride", "three", "five")


def initial(keys, labels, width, size, first, slots, active, keep_pairs, keep_blocks):
    # Learn the same smoothed context prior used by Direct and Corrected.
    # Only the block prior has a different row structure.
    use, target = keys, labels
    if keep_pairs is not None:
        use = tuple(v[keep_pairs] if v is not None else None for v in keys)
        target = tuple(y[keep_pairs] for y in labels)
        active = active & keep_blocks
    base = prior(use, target, width, size)
    del use, target
    pair, left, tri, short, _ = keys
    start = GROUPS + PAIR_COUNT
    rate = base[COARSE] + base[GROUPS:start]
    missing = labels[0] + labels[1] - rate[pair] - rate[left] - base[start:][tri]
    if short is not None:
        missing -= base[start + size :][short]
    # Using the original indices keeps both alignments intact when a
    # tokenizer has some rows without reliable byte-level span labels.
    missing = np.add.reduceat(missing, first)[active]
    ids = slots[active]
    cost = np.bincount(ids, missing, minlength=SLOTS) / (
        np.bincount(ids, minlength=SLOTS) + 4
    )
    return np.concatenate((base, cost.astype(np.float32)))


def joint(task, groups, check, *, steps=56):
    (texts, truth, importance), masks = data()
    words, n, ptr = phases(texts)
    del texts
    wide, rows, first = combine(words, ptr)
    ids, active, tags = index(wide, True)
    del wide
    config = MODELS["direct" if task == "three" else "corrected"]
    width = 1 << config.bits if config.bits else 0
    x, keys, _, triples = features(words, ptr, config)
    del words
    x = expanded(x, ids, active, rows)
    weight = np.tile(importance, 2) * np.float32(2**-0.5)
    x.data *= weight.repeat(np.diff(x.indptr))
    penalty = np.repeat(
        np.array([0.3, 0.9, 1.2, 1.5, 1.8], np.float32),
        [GROUPS, PAIR_COUNT, len(triples), width, SLOTS],
    )
    print(task, x.shape, x.nnz, len(ids), int(active.sum()), flush=True)
    for group in groups:
        init = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            pairs = blocks = None
            if not valid.all():
                pairs = np.tile(valid, 2).repeat(np.diff(ptr))
                blocks = np.tile(valid, 2).repeat(np.diff(rows))
            labels = aligned_labels(mask, n, ptr)
            init[:, j] = initial(
                keys, labels, width, len(triples), first, ids, active, pairs, blocks
            )
            del pairs, blocks, labels, mask
        target = truth[:, group]
        y = np.vstack([target, target - 1]) * weight[:, None]
        coeff = init + solve(x, y - x @ init, penalty, steps=steps)
        for i, col in zip(group, coeff.T, strict=True):
            write("joint-" + task, PROFILES[i][0], pack(col, triples, tags), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=TASKS)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--group", choices=("pilot", "rest", "all"), default="pilot")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    groups = {"pilot": (PILOT,), "rest": (OTHER,), "all": (PILOT, OTHER)}[args.group]
    for task in args.tasks:
        if task == "direct":
            dual(*data(), args.check, False, prefix="technical", groups=groups)
        elif task == "stride":
            if args.group != "all":
                raise ValueError("Stride requires --group all")
            training, labels = data()
            stride_fit.train(
                args.check, data=training, source=labels, name="technical-stride"
            )
        else:
            joint(task, groups, args.check)
