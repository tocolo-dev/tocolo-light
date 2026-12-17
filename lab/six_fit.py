"""Learn six-byte context around the central pair of bytes, without runtime tokenization."""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_fit import (
    COARSE,
    GROUPS,
    MODELS,
    PAIR_COUNT,
    features,
    pack_trigrams,
    prior,
    quantize,
    solve,
    write,
)
from boundary_labels import PROFILES_USED
from boundary_profiles import OTHER
from command_fit import calibration
from language_fit import aligned_labels, phases
from profiles import PROFILES

SLOTS = 1 << 21
MASK = (1 << 48) - 1
LAYOUTS = {
    # Whether to keep the older four-byte correction, and whether to
    # require an extra byte of fingerprint to accept a six-byte match.
    "plain": (False, False),
    "tag": (False, True),
    "deep": (True, True),
}
PILOT = (0, 5, 8, 11)


def contexts(texts, n, ptr, step=2):
    """Six bytes with two right neighbors and up to two left neighbors."""
    assert step in (2, 3)
    sep = b"\xff" * 5
    buf = sep + sep.join(texts) + sep + b"\xff"
    wide = np.ndarray((len(buf) - 7,), "<u8", buf, strides=(1,))
    begin = (n + 5).cumsum(dtype=np.int32) - n - (4 - step)
    out = np.empty(ptr[-1], dtype=np.uint64)
    count = len(n)
    assert len(ptr) == (2 if step == 2 else 1) * count + 1
    for j in range(2 if step == 2 else 1):
        q = ptr[j * count : (j + 1) * count + 1]
        indices = (begin + j - step * q[:-1]).repeat(np.diff(q))
        indices += step * np.arange(q[0], q[-1], dtype=np.int32)
        out[q[0] : q[-1]] = wide[indices] & MASK
    return out


def hash6(words):
    return words * np.uint64(0x9E3779B97F4A7C15)


def index(words, tagged, slots=SLOTS):
    h = hash6(words)
    shift = 64 - (slots.bit_length() - 1)
    key = (h >> shift).astype(np.int32)
    if not tagged:
        return key, None, None
    # Select on calibration frequency alone. Hit testing above the low
    # 32 bits allows all six input bytes to influence the fingerprint.
    tag = (h >> (shift - 8)).astype(np.uint8)
    del h
    vals, freq = np.unique(words, return_counts=True)
    where = (hash6(vals) >> shift).astype(np.int32)
    best = np.zeros(slots, np.uint64)
    arg = (np.minimum(freq, 65535).astype(np.uint64) << 48) | vals
    np.maximum.at(best, where, arg)
    tags = (hash6(best & MASK) >> (shift - 8)).astype(np.uint8)
    # Use exactly the same acceptance rule as the runtime, including
    # accidental fingerprint matches. Disallow singleton-only buckets.
    active = best >> 48 >= 2
    keep = active[key] & (tags[key] == tag)
    return key, keep, tags


def expanded(x, idx, keep, ptr):
    v = np.ones(len(idx), dtype=np.float32) if keep is None else keep.astype(np.float32)
    extra = sp.csr_matrix((v, idx.copy(), ptr.copy()), shape=(x.shape[0], SLOTS))
    extra.eliminate_zeros()
    extra.sum_duplicates()
    return sp.hstack((x, extra), format="csr")


def initialize(keys, labels, width, size, ids, selected):
    base = prior(keys, labels, width, size)
    pair, left, tri, short, _ = keys
    pair_rate = base[COARSE] + base[GROUPS : GROUPS + PAIR_COUNT]
    rest = base[GROUPS + PAIR_COUNT :]
    target = labels[0] + labels[1]
    excess = target - pair_rate[pair] - pair_rate[left] - rest[tri]
    if short is not None:
        excess -= rest[size:][short]
    if selected is not None:
        ids = ids[selected]
        excess = excess[selected]
    residual = np.bincount(ids, excess, minlength=SLOTS) / (
        np.bincount(ids, minlength=SLOTS) + 4
    )
    return np.concatenate((base, residual.astype(np.float32)))


def pack(coef, triples, tags):
    raw = pack_trigrams(quantize(coef[:-SLOTS], None, triples))
    delta = np.clip(np.rint(coef[-SLOTS:] * 64), -128, 127).astype("i1")
    if tags is None:
        return raw + delta.tobytes()
    return raw + np.column_stack((tags, delta.view("u1"))).tobytes()


def train(name, check, pilot):
    use_short, tagged = LAYOUTS[name]
    config = MODELS["corrected" if use_short else "direct"]
    (texts, truth, weights), masks = calibration()
    words, n, ptr = phases(texts)
    longer = contexts(texts, n, ptr)
    np.testing.assert_array_equal((longer >> 8).astype(np.uint32), words)
    ids, selected, tag = index(longer, tagged)
    print(name, len(ids), None if selected is None else int(selected.sum()), flush=True)
    del longer
    x, keys, _, triples = features(words, ptr, config)
    del words
    x = expanded(x, ids, selected, ptr)
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x.data *= w.repeat(np.diff(x.indptr))
    width = 1 << config.bits if config.bits else 0
    penalty = np.repeat(
        np.array([0.3, 0.9, 1.2, 1.5, 1.8], np.float32),
        [GROUPS, PAIR_COUNT, len(triples), width, SLOTS],
    )
    for group in (PILOT,) if pilot else (PROFILES_USED, OTHER):
        initial = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            y = aligned_labels(mask, n, ptr)
            use, active, index6 = keys, selected, ids
            if not valid.all():
                m = np.tile(valid, 2).repeat(np.diff(ptr))
                use = tuple(k[m] if k is not None else None for k in keys)
                y = tuple(t[m] for t in y)
                active = None if selected is None else selected[m]
                index6 = ids[m]
            initial[:, j] = initialize(use, y, width, len(triples), index6, active)
        target = truth[:, group]
        y = np.vstack([target, target - 1]) * w[:, None]
        coeff = initial + solve(x, y - x @ initial, penalty, steps=32 if pilot else 56)
        for i, col in zip(group, coeff.T, strict=True):
            tag_name = ("pilot-six-" if pilot else "six-") + name
            write(tag_name, PROFILES[i][0], pack(col, triples, tag), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=LAYOUTS)
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--check", action="store_true")
    opt = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for name in opt.tasks:
        train(name, opt.check, opt.pilot)
