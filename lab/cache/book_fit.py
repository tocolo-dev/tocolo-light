"""Select frequent space-delimited segments for direct and bucketed lookups."""

import argparse

import numpy as np
from build import put
from cache_lab import LAB, TRAIN
from segment_fit import keys

# isort: split
import v3_fit as fit

BOOKS = LAB / "books"


def vocab(texts):
    starts, begin, size, hashes = keys(texts)
    keep = size <= 16
    h, index, count = np.unique(hashes[keep], return_counts=True, return_inverse=True)
    lens = np.diff(np.append(np.searchsorted(begin, starts), len(begin)))
    return begin, keep, h, index, count, lens


def candidates(h, count, b, lanes):
    assert lanes in (1, 2, 4, 8)
    shift = 64 - b + (lanes.bit_length() - 1)
    slot = (h >> shift).astype("i4")
    order = np.lexsort((np.arange(len(slot))[::-1], -count, slot))
    sortedslot = slot[order]
    group = np.r_[True, sortedslot[1:] != sortedslot[:-1]]
    r = np.arange(len(slot))
    pos = r - np.maximum.accumulate(r * group)
    chosen = pos < lanes
    return order[chosen], sortedslot[chosen] * lanes + pos[chosen]


def fit_counts(mask, ok, info):
    begin, keep, h, index, _, lens = info
    target = np.zeros(len(h), np.uint16)
    if ok.any():
        valid = np.repeat(ok, lens)[keep]
        counts = np.add.reduceat(mask, begin)[keep]
        den = np.bincount(index, valid)
        num = np.bincount(index, counts * valid)
        k = np.floor(num / np.maximum(1, den) + 0.5).astype("u2")
        same = np.bincount(index, valid & (counts == k[index]))
        consistent = (den > 0) & (k > 0) & (k <= 15) & (10 * same >= 9 * den)
        target[consistent] = k[consistent]
    return target


def train(ids, bits, ways):
    texts, _, _, _, spans = fit.load_calibration()
    info = vocab(texts)
    del texts
    h, count = info[2], info[4]
    layouts = {(b, a): candidates(h, count, b, a) for b in bits for a in ways}
    tag = ((h >> 20) & 4095).astype("<u2")
    for i in ids:
        n = fit_counts(*spans(i), info)
        code = np.where(n != 0, tag | (n << 12), np.uint16(0))
        for (b, a), (sel, slot) in layouts.items():
            book = np.zeros(1 << b, "<u2")
            book[slot] = code[sel]
            if a == 1:
                file = TRAIN / f"words-{i}-{b}.bin"
                if file.exists():
                    assert file.read_bytes() == book.tobytes()
                put(file, book.tobytes())
            else:
                put(BOOKS / f"{i}-{b}-{a}.bin", book.tobytes())
            print(i, b, a, round(count[sel].sum() / count.sum(), 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bits", type=int, nargs="+", default=[15, 16, 17, 18, 19, 20])
    ap.add_argument("--ways", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--ids", type=int, nargs="+", default=fit.EXACT)
    args = ap.parse_args()
    if not __debug__ or not set(args.ids) <= set(fit.EXACT):
        raise ValueError("Use checks and independently labeled families")
    train(args.ids, args.bits, args.ways)
