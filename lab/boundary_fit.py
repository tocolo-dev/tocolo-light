"""Fit boundary rates using only the pinned v2 calibration texts and token lengths.

The prior estimates where tokens start. A second, sequence-level ridge
regression corrects systematic errors in sums of those local estimates.
The counting loop only needs the final integer tables.
"""

import argparse
import hashlib
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from boundary_labels import LENGTHS, OUT, PROFILES_USED
from profiles import PROFILES
from v2_fit import (
    COARSE,
    FIT,
    FORMATS,
    GROUPS,
    INPUTS,
    LAB,
    PAIR_COUNT,
    calibration,
    solve,
)


@dataclass(frozen=True)
class Model:
    step: int
    bits: int
    both: bool = False
    tagged: bool = False
    triple: bool = False


MODELS = {
    "single": Model(2, 19),
    "paired": Model(2, 20, both=True),
    "dense": Model(1, 21),
    "tagged": Model(1, 20, tagged=True),
    "direct": Model(2, 0, both=True, triple=True),
    "corrected": Model(2, 20, both=True, triple=True),
}


def hash32(words):
    return words * np.uint32(0x9E3779B9)


def windows(texts, step):
    """Select a center every step bytes, or all internal gaps for step 1."""
    assert step in (1, 2, 3)
    lengths = np.array(list(map(len, texts)), dtype=np.int32)
    counts = lengths - 1 if step == 1 else (lengths + step - 1) // step
    ptr = np.zeros(len(texts) + 1, dtype=np.int32)
    counts.cumsum(out=ptr[1:])
    # A window starts one byte before its first center. Step 3 uses
    # the high three bytes and ignores the extra byte on the left.
    start = (lengths + 3).cumsum(dtype=np.int32) - lengths - 3
    padded = b"\xff" * 3
    raw = padded + padded.join(texts) + padded
    words = np.ndarray((len(raw) - 3,), "<u4", raw, strides=(1,))
    indices = (start + 2 - step * ptr[:-1]).repeat(counts)
    indices += step * np.arange(ptr[-1], dtype=np.int32)
    return words[indices], lengths, ptr


def targets(lengths, ptr, tokens, sizes, step):
    """A one at each token start, including starts inside UTF-8 scalars."""
    ends = sizes.cumsum(dtype=np.int32)
    assert len(ends) == tokens.sum() and sizes.min() >= 1
    assert np.array_equal(ends[tokens.cumsum() - 1], lengths.cumsum())
    starts = np.zeros(lengths.sum() + 1, dtype=np.float32)
    starts[ends - sizes] = 1
    return centered(starts, lengths, ptr, step)


def centered(starts, lengths, ptr, step):
    """Align token starts with the two middle bytes of a scoring window."""
    if step == 1:
        # The first start is certain. Learn each remaining gap once.
        mask = np.ones(lengths.sum() + 1, dtype=bool)
        mask[lengths.cumsum() - lengths] = False
        mask[-1] = False
        return starts[mask], None

    # Two starts per step. An odd length contributes no padded start.
    loc = lengths.cumsum(dtype=np.int32) - lengths - 2 * ptr[:-1]
    loc = loc.repeat(np.diff(ptr)) + 2 * np.arange(ptr[-1], dtype=np.int32)
    first, second = starts[loc], starts[loc + 1]
    second[ptr[1:][lengths % 2 == 1] - 1] = 0
    return second, first


def select(words, bits):
    # The most frequent context owns its bucket. Larger keys break ties.
    unique, counts = np.unique(words, return_counts=True)
    ids = hash32(unique) >> (32 - bits)
    winners = np.zeros(1 << bits, dtype=np.uint64)
    np.maximum.at(winners, ids, (counts.astype(np.uint64) << 32) | unique)
    return winners.astype(np.uint32)


def features(words, ptr, config):
    """Build sparse counts and retain the keys used to estimate the prior."""

    def sparse(indices, width, keep=None):
        values = (
            np.ones(len(indices), np.float32)
            if keep is None
            else keep.astype(np.float32)
        )
        # CSR duplicate reduction can mutate both arrays. Do not share row
        # pointers or column indices with other features or the prior.
        x = sp.csr_matrix(
            (values, indices.copy(), ptr.copy()), shape=(len(ptr) - 1, width)
        )
        x.sum_duplicates()
        x.eliminate_zeros()
        assert x.sum(dtype=np.float64) == (len(indices) if keep is None else keep.sum())
        return x

    pair = ((words >> 8) & 0xFFFF).astype(np.int32)
    left = (words & 0xFFFF).astype(np.int32) if config.both else None
    pairs = sparse(pair, PAIR_COUNT)
    groups = sparse(COARSE[pair], GROUPS)
    if left is not None:
        pairs += sparse(left, PAIR_COUNT)
        groups += sparse(COARSE[left], GROUPS)
    parts = [groups, pairs]
    triples = np.empty(0, dtype=np.uint32)
    triple = key = keep = tags = None
    if config.triple:
        # The design matrix only needs occupied trigrams. Expand the dense
        # lookup table after fitting, using the pair prior for unseen keys.
        triples, indices = np.unique(words & 0xFFFFFF, return_inverse=True)
        triple = indices.astype(np.int32)
        parts.append(sparse(triple, len(triples)))
    if config.bits:
        key = (hash32(words) >> (32 - config.bits)).astype(np.int32)
        tags = select(words, config.bits) if config.tagged else None
        keep = tags[key] == words if config.tagged else None
        parts.append(sparse(key, 1 << config.bits, keep))
    x = sp.hstack(parts, format="csr")
    return x, (pair, left, triple, key, keep), tags, triples


def prior(keys, labels, width, triple_count, *, known=None):
    pair, left, triple, key, keep = keys
    right_start, left_start = labels
    y = right_start if left_start is None else right_start + left_start
    freq = np.bincount(pair, minlength=PAIR_COUNT)
    obs = np.bincount(
        pair, right_start if left is not None else y, minlength=PAIR_COUNT
    )
    if left is not None:
        freq += np.bincount(left, minlength=PAIR_COUNT)
        obs += np.bincount(left, left_start, minlength=PAIR_COUNT)
    # Smooth infrequent pairs towards the coarse character classes.
    group = (np.bincount(COARSE, obs) + 0.25) / (np.bincount(COARSE, freq) + 1)
    costs = (obs + group[COARSE]) / (freq + 1)
    residual = y - costs[pair]
    if left is not None:
        residual -= costs[left]
    parts = [group, costs - group[COARSE]]
    if triple is not None:
        # Keep full pair rates for backoff. Let the triple fit only the
        # residual left after the fixed four-byte correction, if any.
        if known is not None:
            residual -= known
        adjustment = np.bincount(triple, residual, minlength=triple_count) / (
            np.bincount(triple, minlength=triple_count) + 3
        )
        parts.append(adjustment)
        residual -= adjustment[triple]
    if key is not None:
        if keep is not None:
            key, residual = key[keep], residual[keep]
        correction = np.bincount(key, residual, minlength=width) / (
            np.bincount(key, minlength=width) + 6
        )
        parts.append(correction)
    return np.concatenate(parts).astype(np.float32)


def quantize(coeff, tags, triples):
    pair = coeff[COARSE] + coeff[GROUPS : GROUPS + PAIR_COUNT]
    context = coeff[GROUPS + PAIR_COUNT :]
    if len(triples):
        # Low byte comes first. Materialize ab + bc + abc in one lookup.
        pair = (pair.reshape(1, 256, 256) + pair.reshape(256, 256, 1)).ravel()
        pair[triples] += context[: len(triples)]
        context = context[len(triples) :]
    p = np.rint(pair * 4096)
    assert np.abs(p).max() < 32768
    if not len(context):
        return p.astype("<i2").tobytes()
    if tags is not None:
        scaled = np.rint(context * 4096)
        assert np.abs(scaled).max() < 32768
        # Upper bits of the multiplicative hash select the slot. Its lower
        # 16 bits complete the fingerprint because multiplication is invertible.
        h = (hash32(tags) & 0xFFFF) | (scaled.astype(np.int32).astype(np.uint32) << 16)
        packed = h.astype("<u4").tobytes()
    else:
        scaled = np.rint(context * 32)
        assert np.abs(scaled).max() < 128
        packed = scaled.astype("i1").tobytes()
    return p.astype("<i2").tobytes() + packed


def load_sizes(family):
    data = bytearray()
    for split in ("fit", "formats"):
        part = (OUT / f"{split}-{family}.lengths").read_bytes()
        if hashlib.sha256(part).hexdigest() != LENGTHS[split, family]:
            raise ValueError("Changed token lengths")
        data.extend(part)
    return np.frombuffer(data, dtype=np.uint8)


def fit(
    config,
    texts,
    truth,
    weights,
    profiles=PROFILES_USED,
    mask_loader=None,
    *,
    shared=None,
):
    width = (1 << config.bits) if config.bits else 0
    words, lengths, ptr = windows(texts, config.step)
    x, keys, tags, triples = features(words, ptr, config)
    offsets = None
    if shared is not None:
        if config != MODELS["direct"] or shared.shape != (1 << 20,):
            raise ValueError("Shared corrections require stride-two direct rates")
        offsets = shared[hash32(words) >> 12].astype(np.float32) / 32
        contribution = np.add.reduceat(offsets, ptr[:-1])
    del words
    init = []
    for j, i in enumerate(profiles):
        current = keys
        local = offsets
        if mask_loader is None:
            sizes = load_sizes(PROFILES[i][0])
            labels = targets(
                lengths, ptr, truth[:, j].astype(np.int32), sizes, config.step
            )
        else:
            starts, valid = mask_loader(i, lengths, truth[:, j])
            if not valid.any():
                # Keep a pure total-count fit for backends without source spans.
                init.append(np.zeros(x.shape[1], np.float32))
                continue
            labels = centered(starts, lengths, ptr, config.step)
            if not valid.all():
                keep = valid.repeat(np.diff(ptr))
                if shared is not None:
                    local = offsets[keep]
                current = tuple(k[keep] if k is not None else None for k in keys)
                labels = tuple(v[keep] if v is not None else None for v in labels)
        init.append(prior(current, labels, width, len(triples), known=local))
    anchor = np.stack(init, axis=1)
    del keys, current
    x.data *= np.repeat(weights, np.diff(x.indptr))
    y = truth - int(config.step == 1)
    if shared is not None:
        y = y - contribution[:, None]
    y = y * weights[:, None]
    penalty = np.repeat(
        np.array([0.3, 0.9, 1.2, 1.5 if config.triple else 1.2], np.float32),
        [GROUPS, PAIR_COUNT, len(triples), width],
    )
    correction = solve(x, y - x @ anchor, penalty)
    return [quantize(column, tags, triples) for column in (anchor + correction).T]


def pack_trigrams(blob):
    """Use one byte with an offset of 64 and leave any hash bytes unchanged."""
    rates = np.frombuffer(blob, "<i2", count=1 << 24).astype(np.float32)
    compact = np.clip(np.rint(rates / 64) + 64, 0, 255).astype(np.uint8)
    return compact.tobytes() + blob[1 << 25 :]


def write(name, family, blob, check):
    path = OUT / f"{name}-{family}.bin"
    if check:
        if blob != path.read_bytes():
            raise ValueError(f"Changed {path}")
    else:
        path.write_bytes(blob)
    print(name, family, len(blob), hashlib.sha256(blob).hexdigest(), flush=True)


def model_data():
    texts, labels, w = calibration(FIT, INPUTS)
    more, other, w2 = calibration(LAB / "formats", FORMATS)
    texts.extend(more)
    # Reduce the influence of the generated format probes.
    weights = np.concatenate([w, w2]) ** 0.9
    weights[len(w) :] *= 0.45
    return texts, np.vstack([labels, other]), weights


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--only", choices=MODELS)
    args = cli.parse_args()
    texts, truth, weights = model_data()
    y = truth[:, PROFILES_USED].copy()
    for name, model in MODELS.items():
        if args.only and name != args.only:
            continue
        print(name, model, flush=True)
        for profile, blob in zip(
            PROFILES_USED, fit(model, texts, y, weights), strict=True
        ):
            family = PROFILES[profile][0]
            write(name, family, blob, args.check)
            if model.triple:
                write(name + "8", family, pack_trigrams(blob), args.check)


if __name__ == "__main__":
    main()
