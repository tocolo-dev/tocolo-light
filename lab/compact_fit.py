"""Learn compact boundary tables with the frozen calibration corpus only."""

import argparse

import numpy as np
from boundary_fit import (
    COARSE,
    GROUPS,
    MODELS,
    PAIR_COUNT,
    Model,
    centered,
    features,
    fit,
    hash32,
    model_data,
    pack_trigrams,
    prior,
    solve,
    windows,
    write,
)
from boundary_labels import OUT
from boundary_profiles import EXACT, mask_loader
from profiles import PROFILES

PROXY = tuple(i for i in range(len(PROFILES)) if i not in EXACT)
ALL = EXACT + PROXY


def pack(values):
    """One byte per boundary, in units of 1/64 token with a bias of 64."""
    return np.clip(np.rint(64 * values) + 64, 0, 255).astype("u1").tobytes()


def pooled(bits):
    """Average the 19 training-only context tables at the requested precision."""
    n = 1 << bits
    sums = np.zeros(n, np.int32)
    for i in EXACT:
        data = np.fromfile(
            OUT / f"paired-{PROFILES[i][0]}.bin", "i1", offset=2 * PAIR_COUNT
        )
        assert data.shape == (1 << 20,)
        sums += data.reshape(n, -1).sum(axis=1).astype(np.int32)
    return np.rint(sums / (len(EXACT) * (1 << (20 - bits)))).astype("i1")


def refit_pairs(texts, truth, weights, check):
    """Fit two adjacent pair scores jointly with and without a fixed correction."""
    config = Model(2, 0, both=True)
    words, n, ptr = windows(texts, 2)
    x, keys, _, _ = features(words, ptr, config)
    fixed = pooled(20)
    write("compact", "context", fixed.tobytes(), check)
    h = fixed[hash32(words) >> 12].astype(np.float32) / 32
    correction = np.add.reduceat(h, ptr[:-1])
    anchors = []
    masks = mask_loader()
    for i in ALL:
        if i in PROXY:
            anchors.append(np.zeros(x.shape[1], np.float32))
            continue
        starts, valid = masks(i, n, truth[:, i])
        if not valid.any():
            anchors.append(np.zeros(x.shape[1], np.float32))
            continue
        labels = centered(starts, n, ptr, 2)
        current = keys
        if not valid.all():
            keep = valid.repeat(np.diff(ptr))
            current = tuple(k[keep] if k is not None else None for k in keys)
            labels = tuple(a[keep] for a in labels)
        # Keep the pair prior identical. Only the sequence-level fit differs.
        anchors.append(prior(current, labels, 0, 0))
    x.data *= weights.repeat(np.diff(x.indptr))
    penalty = np.repeat(np.array([0.3, 0.9], np.float32), [GROUPS, PAIR_COUNT])
    init = np.stack(anchors, axis=1)
    for name, y in (
        ("pairs", truth[:, ALL]),
        ("pooled", truth[:, ALL] - correction[:, None]),
    ):
        coeff = init + solve(x, y * weights[:, None] - x @ init, penalty)
        rates = coeff[COARSE] + coeff[GROUPS:]
        for j, i in enumerate(ALL):
            write(name, PROFILES[i][0], pack(rates[:, j]), check)


def total_only(i, n, y):
    """Use whole-text targets only for the seven estimated references."""
    assert i in PROXY
    return None, np.zeros(len(n), dtype=bool)


def regular_fit(texts, truth, weights, check, name, config, ids):
    masks = total_only if ids == PROXY else mask_loader()
    tables = fit(config, texts, truth[:, ids].copy(), weights, ids, masks)
    for i, table in zip(ids, tables, strict=True):
        if config.triple:
            raw = pack_trigrams(table)
        else:
            base = np.frombuffer(table, "<i2", count=PAIR_COUNT)
            raw = pack(base.astype(np.float32) / 4096) + table[2 * PAIR_COUNT :]
        write(name, PROFILES[i][0], raw, check)


def train(check, only):
    data = model_data()
    if only in (None, "pairs"):
        refit_pairs(*data, check)
    if only in (None, "hash"):
        for ids in (EXACT, PROXY):
            regular_fit(*data, check, "compact", Model(2, 18, both=True), ids)
    if only in (None, "proxy"):
        for name in ("direct", "corrected"):
            regular_fit(*data, check, name + "8", MODELS[name], PROXY)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--only", choices=("pairs", "hash", "proxy"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(args.check, args.only)
