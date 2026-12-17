"""One correction per three bytes, with a six-byte context."""

import argparse

import numpy as np
import stride_fit as base
from boundary_fit import GROUPS, PAIR_COUNT, solve, windows, write
from boundary_labels import PROFILES_USED
from boundary_profiles import OTHER
from command_fit import calibration
from profiles import PROFILES
from six_fit import SLOTS, contexts, expanded, index


def train(check):
    (texts, truth, weights), masks = calibration()
    words, n, ptr = windows(texts, 3)
    longer = contexts(texts, n, ptr, 3)
    del texts
    np.testing.assert_array_equal(longer.astype(np.uint32), words)
    ids, active, tags = index(longer, True)
    del longer
    x, keys, triples = base.design(words >> 8, ptr)
    x = expanded(x, ids, active, ptr)
    x.data *= weights.repeat(np.diff(x.indptr))
    print(len(words), int(active.sum()), len(triples), flush=True)
    # An extra bucket keeps invalid hits out of the prior at real slots.
    # Drop the extra coefficient before applying the ridge update.
    context = np.where(active, ids, SLOTS)
    penalty = np.repeat(
        np.array([0.3, 0.9, 0.9, 1.2, 1.8], np.float32),
        [GROUPS, 256, PAIR_COUNT, len(triples), SLOTS],
    )
    for group in (PROFILES_USED, OTHER):
        init = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            labels = base.starts(mask, n, ptr)
            total = np.add.reduceat(sum(labels), ptr[:-1])
            np.testing.assert_array_equal(total[valid], truth[valid, i])
            labels[0][ptr[:-1]] -= base.START
            use = keys
            key = context
            if not valid.all():
                m = valid.repeat(np.diff(ptr))
                key = key[m]
                labels = tuple(v[m] for v in labels)
                use = tuple(v[m] for v in keys)
            init[:, j] = base.prior(
                use, labels, len(triples), context=key, width=SLOTS + 1
            )[:-1]
        y = (truth[:, group] - base.START) * weights[:, None]
        coeff = init + solve(x, y - x @ init, penalty)
        for i, col in zip(group, coeff.T, strict=True):
            raw = base.pack(col[:-SLOTS], triples)
            delta = np.clip(np.rint(col[-SLOTS:] * 64), -128, 127).astype("i1")
            packed = np.column_stack((tags, delta.view("u1"))).tobytes()
            write("six-trio", PROFILES[i][0], raw + packed, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(cli.parse_args().check)
