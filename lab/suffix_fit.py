"""Learn one integer read per pair with progressively more suffix information."""

import argparse

import numpy as np
from boundary_count import EXACT
from boundary_fit import solve, write
from boundary_labels import OUT
from delta_fit import sums
from energy import digest
from language_fit import aligned_labels, phases
from machine_fit import data
from profiles import PROFILES
from projection_benchmark import REPRESENTATIVE, check_frozen
from projection_fit import matrix

REST = tuple(i for i in EXACT if i not in REPRESENTATIVE)


def name(width):
    return "quick-direct" if width == 0 else f"suffix-{width}"


def learn(width, group, check):
    # Start with all three bytes, adding the first two bits of the fourth
    # just as in the pilot. Each later pass splits a prefix in two. When
    # a suffix is unseen its inherited score remains exact.
    prev = 0 if width == 2 else width - 1
    capacity = 1 << (24 + prev)
    slots = 1 << (24 + width)
    frozen = check_frozen()
    (texts, truth, wt), masks = data()
    words, lengths, ptr = phases(texts)
    del texts
    active, ids = np.unique(words & (slots - 1), return_inverse=True)
    ids = ids.astype(np.int32)
    words &= capacity - 1
    weights = np.tile(wt, 2) * np.float32(2**-0.5)
    x = matrix(ids, ptr, weights, len(active))
    print(width, group, x.shape, x.nnz, flush=True)
    target = truth[:, group]
    residual = np.vstack([target, target - 1])
    initial = np.zeros((len(active), len(group)), np.float32)
    parent = {}
    for j, i in enumerate(group):
        family = PROFILES[i][0]
        path = OUT / f"{name(prev)}-{family}.bin"
        if prev == 0 and i in REPRESENTATIVE:
            assert digest(path) == frozen["parameters"][family]["quick-direct"]
        scores = np.memmap(path, mode="r", dtype="u1", shape=(capacity,))
        assert path.stat().st_size == capacity
        parent[i] = scores
        contribution = (scores[words].astype(np.float32) - 64) / 64
        residual[:, j] -= sums(contribution, ptr)
        starts, valid = masks(i, lengths, truth[:, i])
        if valid.any():
            a, b = aligned_labels(starts, lengths, ptr)
            gap = a + b - contribution
            sel = ids
            if not valid.all():
                ok = np.tile(valid, 2).repeat(np.diff(ptr))
                sel, gap = ids[ok], gap[ok]
            initial[:, j] = np.bincount(sel, gap, minlength=len(active)) / (
                np.bincount(sel, minlength=len(active)) + 4
            )
            del a, b, gap, sel
        del starts, contribution
    penalty = np.full(len(active), 1.8, dtype=np.float32)
    delta = initial + solve(x, residual * weights[:, None] - x @ initial, penalty)
    for i, adjustment in zip(group, delta.T, strict=True):
        family = PROFILES[i][0]
        raw = np.tile(np.asarray(parent[i]), slots // capacity)
        before = raw[active].astype(np.float32)
        raw[active] = np.clip(np.rint(before + 64 * adjustment), 0, 255).astype("u1")
        if width == 2 and i in REPRESENTATIVE:
            # Independently reproduce the pilot before moving on.
            assert raw.tobytes() == (OUT / f"view-low02-{family}.bin").read_bytes()
        write(name(width), family, raw.tobytes(), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("widths", nargs="+", type=int, choices=(2, 3, 4))
    cli.add_argument(
        "--others",
        action="store_true",
        help="Extend the chosen widths to 15 more tokenizer families",
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    for width in args.widths:
        learn(width, REST if args.others else REPRESENTATIVE, args.check)
