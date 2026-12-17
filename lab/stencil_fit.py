"""Choose which bits of the surrounding six bytes should share a correction."""

import argparse

import numpy as np
from boundary_count import EXACT
from boundary_fit import solve, write
from boundary_labels import OUT
from delta_fit import design, sums
from language_fit import aligned_labels, phases
from profiles import PROFILES
from six_fit import MASK, SLOTS, contexts, hash6
from technical_fit import data
from world_benchmark import REPRESENTATIVE

# Little endian. For abcdef, c and d are the pair being scored.
# In every case the three-byte base address uses bcd unchanged.
MASKS = {
    "ahead": 0xFFFFFFFFFF00,  # bcdef
    "behind": 0x00FFFFFFFFFF,  # abcde
    "rim": 0xE0FFFFFFFFE0,  # keep the top three bits at each edge
    "case": 0xDFDFDFDFDFDF,  # ignore bit 5 throughout the correction
    "outer": 0xE0DFFFFFDFE0,  # combine the two operations outside cd
    "every": MASK,  # control without any projection
}
PILOT = (*REPRESENTATIVE, 12, 14)
OTHER = tuple(i for i in EXACT if i not in PILOT)


def project(wide, name):
    return (hash6(wide & np.uint64(MASKS[name])) >> 43).astype(np.int32)


def prepare():
    (texts, truth, importance), masks = data()
    words, n, ptr = phases(texts)
    wide = contexts(texts, n, ptr)
    np.testing.assert_array_equal((wide >> 8).astype(np.uint32), words)
    return wide, n, ptr, truth, importance, masks


def fit(name, group, dataset, check, steps=56):
    wide, n, ptr, truth, importance, masks = dataset
    w = np.tile(importance, 2) * np.float32(2**-0.5)
    ids = project(wide, name)
    x = design(ids, np.ones(len(ids), bool), ptr, w)
    penalty = np.full(SLOTS, 1.8, dtype=np.float32)
    print(name, len(ids), x.nnz, flush=True)
    init = np.zeros((SLOTS, len(group)), np.float32)
    target = truth[:, group]
    residual = np.vstack([target, target - 1])
    addresses = (wide >> 8).astype(np.uint32) & 0xFFFFFF
    freq = np.bincount(ids, minlength=SLOTS)
    for j, i in enumerate(group):
        direct = np.fromfile(OUT / f"command-direct-{PROFILES[i][0]}.bin", "u1")
        assert len(direct) == 1 << 24
        fixed = (direct[addresses].astype(np.float32) - 64) / 64
        residual[:, j] -= sums(fixed, ptr)
        mask, valid = masks(i, n, truth[:, i])
        if not valid.any():
            continue
        y, z = aligned_labels(mask, n, ptr)
        dev = y + z - fixed
        use, counts = ids, freq
        if not valid.all():
            good = np.tile(valid, 2).repeat(np.diff(ptr))
            use, dev = ids[good], dev[good]
            counts = np.bincount(use, minlength=SLOTS)
        init[:, j] = np.bincount(use, dev, minlength=SLOTS) / (counts + 4)
        del y, z, mask, fixed, dev, use
    coeff = init + solve(x, residual * w[:, None] - x @ init, penalty, steps=steps)
    for i, col in zip(group, coeff.T, strict=True):
        delta = np.clip(np.rint(col * 64), -128, 127).astype("i1")
        write("stencil-" + name, PROFILES[i][0], delta.tobytes(), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=tuple(MASKS))
    cli.add_argument("--group", choices=("pilot", "rest", "all"), default="pilot")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    batch = prepare()
    for task in args.tasks:
        if args.group != "rest":
            fit(task, PILOT, batch, args.check)
        if args.group != "pilot":
            fit(task, OTHER, batch, args.check)
