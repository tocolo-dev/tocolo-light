"""Learn one additive byte per disjoint three-byte block, entirely offline."""

import argparse

import numpy as np
import scipy.sparse as sp
from boundary_fit import COARSE, GROUPS, PAIR_COUNT, model_data, solve, windows, write
from boundary_labels import PROFILES_USED
from boundary_profiles import EXACT, OTHER, mask_loader
from profiles import PROFILES

# Account separately for the guaranteed start of the text. The remaining
# fraction is learned with the ordinary block-initial cost.
START = 40 / 64
# A missing predecessor uses the existing control-byte class for backoff.
LEAD = COARSE[np.arange(256) << 8]


def starts(mask, lengths, ptr):
    """Align source spans to the three bytes. Padded positions have no start."""
    offset = lengths.cumsum(dtype=np.int32) - lengths - 3 * ptr[:-1]
    pos = offset.repeat(np.diff(ptr)) + 3 * np.arange(ptr[-1], dtype=np.int32)
    mask = np.append(mask, np.float32(0))
    a, b, c = mask[pos], mask[pos + 1], mask[pos + 2]
    b[ptr[1:][lengths % 3 == 1] - 1] = 0
    c[ptr[1:][lengths % 3 != 0] - 1] = 0
    return a, b, c


def design(words, ptr):
    def sparse(keys, size):
        ones = np.ones(len(keys), np.float32)
        x = sp.csr_matrix((ones, keys.copy(), ptr.copy()), shape=(len(ptr) - 1, size))
        x.sum_duplicates()
        assert x.sum(dtype=np.float64) == len(keys)
        return x

    # Each block abc has an unknown preceding byte. Use the marginal
    # frequency for a and the full pair rates for a|b and b|c.
    lead = (words & 255).astype(np.int32)
    left = (words & 65535).astype(np.int32)
    right = (words >> 8).astype(np.int32)
    triples, inverse = np.unique(words, return_inverse=True)
    key = inverse.astype(np.int32)
    groups = (
        sparse(LEAD[lead], GROUPS)
        + sparse(COARSE[left], GROUPS)
        + sparse(COARSE[right], GROUPS)
    )
    pairs = sparse(left, PAIR_COUNT) + sparse(right, PAIR_COUNT)
    parts = [groups, sparse(lead, 256), pairs, sparse(key, len(triples))]
    x = sp.hstack(parts, format="csr")
    return x, (lead, left, right, key), triples


def prior(keys, labels, size, *, context=None, width=0, packed=False):
    lead, left, right, key = keys
    a, b, c = labels
    n = np.bincount(lead, minlength=256)
    count = np.bincount(left, minlength=PAIR_COUNT) + np.bincount(
        right, minlength=PAIR_COUNT
    )
    first = np.bincount(lead, a, minlength=256)
    obs = np.bincount(left, b, minlength=PAIR_COUNT) + np.bincount(
        right, c, minlength=PAIR_COUNT
    )

    def pool(v, q):
        return np.bincount(LEAD, v, minlength=GROUPS) + np.bincount(
            COARSE, q, minlength=GROUPS
        )

    group = (pool(first, obs) + 0.25) / (pool(n, count) + 1)
    marginal = (first + group[LEAD]) / (n + 1)
    pair = (obs + group[COARSE]) / (count + 1)
    err = a + b + c - marginal[lead] - pair[left] - pair[right]
    parts = [group, marginal - group[LEAD], pair - group[COARSE]]
    if not packed:
        adjustment = np.bincount(key, err, minlength=size) / (
            np.bincount(key, minlength=size) + 3
        )
        parts.append(adjustment)
        if context is not None:
            err -= adjustment[key]
    if context is not None:
        parts.append(
            np.bincount(context, err, minlength=width)
            / (np.bincount(context, minlength=width) + 6)
        )
    return np.concatenate(parts).astype(np.float32)


def pack(coeff, triples):
    group, lead, pair, triple = np.split(
        coeff, [GROUPS, GROUPS + 256, GROUPS + 256 + PAIR_COUNT]
    )
    lead = lead + group[LEAD]
    pair = pair + group[COARSE]
    # Construct the table a segment at a time to bound temporary storage.
    out = np.empty(1 << 24, dtype="u1")
    for offset in range(0, len(out), 1 << 20):
        idx = np.arange(offset, offset + (1 << 20), dtype=np.uint32)
        cost = lead[idx & 255] + pair[idx & 65535] + pair[idx >> 8]
        lo, hi = np.searchsorted(triples, [offset, offset + len(idx)])
        cost[triples[lo:hi] - offset] += triple[lo:hi]
        out[offset : offset + len(idx)] = np.clip(np.rint(cost * 64) + 64, 0, 255)
    return out.tobytes()


def train(check, *, data=None, source=None, name="stride3"):
    texts, truth, weights = model_data() if data is None else data
    words, lengths, ptr = windows(texts, 3)
    x, keys, triples = design(words >> 8, ptr)
    masks = mask_loader() if source is None else source
    anchors = {}
    for i in EXACT:
        mask, valid = masks(i, lengths, truth[:, i])
        if not valid.any():
            anchors[i] = np.zeros(x.shape[1], np.float32)
            continue
        labels = starts(mask, lengths, ptr)
        total = np.add.reduceat(sum(labels), ptr[:-1])
        np.testing.assert_array_equal(total[valid], truth[valid, i])
        labels[0][ptr[:-1]] -= START
        current = keys
        if not valid.all():
            keep = valid.repeat(np.diff(ptr))
            current = tuple(k[keep] for k in keys)
            labels = tuple(v[keep] for v in labels)
        anchors[i] = prior(current, labels, len(triples))
    x.data *= weights.repeat(np.diff(x.indptr))
    penalty = np.repeat(
        np.array([0.3, 0.9, 0.9, 1.2], np.float32),
        [GROUPS, 256, PAIR_COUNT, len(triples)],
    )
    for group in (PROFILES_USED, OTHER):
        init = np.stack([anchors[i] for i in group], axis=1)
        y = (truth[:, group] - START) * weights[:, None]
        coeff = init + solve(x, y - x @ init, penalty)
        for i, column in zip(group, coeff.T, strict=True):
            write(name, PROFILES[i][0], pack(column, triples), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(cli.parse_args().check)
