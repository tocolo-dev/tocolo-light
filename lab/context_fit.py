"""Give each three-byte block its preceding byte, with three storage layouts."""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_fit import (
    COARSE,
    GROUPS,
    PAIR_COUNT,
    hash32,
    model_data,
    solve,
    windows,
    write,
)
from boundary_labels import PROFILES_USED
from boundary_profiles import OTHER, mask_loader
from compact_fit import PROXY
from compact_fit import pack as byte_rates
from profiles import PROFILES
from stride_fit import LEAD, START, design, pack, prior, starts

# ABC in one lookup with a correction indexed by the preceding pair PA
# or a hash of PABC. The third fit also factors ABC into two pair lookups.
WIDTHS = {"bridge": 1 << 16, "quad": 1 << 18, "split": 1 << 18, "stride3": 0}


def pack_pairs(coeff):
    group, lead, pair = np.split(coeff, [GROUPS, GROUPS + 256])
    lead = (lead + group[LEAD])[np.arange(PAIR_COUNT) & 255]
    pair = pair + group[COARSE]
    return byte_rates(lead + pair) + byte_rates(pair)


def train(name, data, check):
    texts, truth, weights = data
    words, lengths, ptr = windows(texts, 3)
    x, keys, triples = design(words >> 8, ptr)
    width = WIDTHS[name]
    packed = name == "split"
    if packed:
        x = x[:, : GROUPS + 256 + PAIR_COUNT]
    context = None
    if width:
        k = words & 65535 if name == "bridge" else hash32(words) >> 14
        context = k.astype(np.int32)
        h = sp.csr_matrix(
            (np.ones(len(k), np.float32), context.copy(), ptr.copy()),
            shape=(x.shape[0], width),
        )
        h.sum_duplicates()
        assert h.sum(dtype=np.float64) == len(k)
        x = sp.hstack((x, h), format="csr")
    x.data *= weights.repeat(np.diff(x.indptr))
    penalty = np.repeat(
        np.array([0.3, 0.9, 0.9, 1.2, 1.5], np.float32),
        [GROUPS, 256, PAIR_COUNT, 0 if packed else len(triples), width],
    )
    masks = mask_loader()
    for group in (PROFILES_USED, OTHER, PROXY) if width else (PROXY,):
        init = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            if i in PROXY:
                continue
            mask, valid = masks(i, lengths, truth[:, i])
            if not valid.any():
                continue
            labels = starts(mask, lengths, ptr)
            total = np.add.reduceat(sum(labels), ptr[:-1])
            np.testing.assert_array_equal(total[valid], truth[valid, i])
            labels[0][ptr[:-1]] -= START
            current, ctx = keys, context
            if not valid.all():
                keep = valid.repeat(np.diff(ptr))
                current = tuple(k[keep] for k in keys)
                ctx = context[keep]
                labels = tuple(v[keep] for v in labels)
            init[:, j] = prior(
                current, labels, len(triples), context=ctx, width=width, packed=packed
            )
        y = (truth[:, group] - START) * weights[:, None]
        coeff = init + solve(x, y - x @ init, penalty)
        for i, column in zip(group, coeff.T, strict=True):
            rates, delta = np.split(column, [len(column) - width])
            base = pack_pairs(rates) if packed else pack(rates, triples)
            correction = np.clip(np.rint(delta * 32), -128, 127).astype("i1")
            write(name, PROFILES[i][0], base + correction.tobytes(), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--only", choices=tuple(WIDTHS))
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    data = model_data()
    for name in (args.only,) if args.only else WIDTHS:
        train(name, data, args.check)
