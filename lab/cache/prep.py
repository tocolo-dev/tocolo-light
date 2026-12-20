"""Prepare the eight allowed calibration splits for compact-table experiments."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "climb"))
from build import OUT, PROJECT, digest, put
from segment_fit import keys

sys.path.insert(0, str(PROJECT / "lab"))
import v3_fit as fit

LAB = OUT / "cache"
TRAIN = LAB / "train"
BITS = (10, 12, 13, 14, 15, 16, 17, 18, 19, 20)


def prepare():
    if not __debug__:
        raise ValueError("Use checks")
    TRAIN.mkdir(parents=True, exist_ok=True)
    texts, y, w, lengths, spans = fit.load_calibration()
    assert len(texts) == 894014
    print("calibration rows, bytes", len(texts), lengths.sum(), flush=True)
    windows, n, ptr = fit.build_windows_dual(texts)
    np.testing.assert_array_equal(n, lengths)
    np.save(TRAIN / "windows.npy", windows)
    np.savez(TRAIN / "targets.npz", y=y, w=w, lengths=n, ptr=ptr)
    print("dual windows", ptr[-1], flush=True)
    del windows
    starts, begin, size, hashes = keys(texts)
    del texts
    keep = size <= 16
    vocab, index, freq = np.unique(
        hashes[keep], return_inverse=True, return_counts=True
    )
    lens = np.diff(np.append(np.searchsorted(begin, starts), len(begin)))
    priority = (freq << 32) | np.arange(len(vocab))
    assert len(vocab) < 2**32 and freq.max() < 2**31
    slots = {}
    for b in BITS:
        slot = (vocab >> (64 - b)).astype("i4")
        best = np.zeros(1 << b, "i8")
        np.maximum.at(best, slot, priority)
        slots[b] = (slot, best[slot] == priority)
    print("segments, distinct", len(begin), len(vocab), flush=True)
    for i in fit.EXACT:
        mask, ok = spans(i)
        target = np.zeros(len(vocab), np.uint32)
        if ok.any():
            valid = np.repeat(ok, lens)[keep]
            counts = np.add.reduceat(mask, begin)[keep]
            den = np.bincount(index, valid)
            num = np.bincount(index, counts * valid)
            k = np.floor(num / np.maximum(1, den) + 0.5).astype("u4")
            same = np.bincount(index, valid & (counts == k[index]))
            hit = (den > 0) & (k > 0) & (k <= 15) & (10 * same >= 9 * den)
            target[hit] = k[hit]
            del counts, valid
        for b in BITS:
            slot, selected = slots[b]
            take = selected & (target > 0)
            table = np.zeros(1 << b, "<u2")
            tag = ((vocab[take] >> 20) & 4095).astype("<u2")
            table[slot[take]] = tag | (target[take] << 12)
            put(TRAIN / f"words-{i}-{b}.bin", table.tobytes())
        if ok.any():
            left, right = fit.aligned_labels(mask, lengths, ptr)
            starts2 = (left + right).astype("u1")
            if not ok.all():
                starts2[~np.tile(ok, 2).repeat(np.diff(ptr))] = 255
            np.save(TRAIN / f"starts-{i}.npy", starts2)
            del left, right, starts2
        print("profile", i, "covered", ok.sum(), flush=True)
    info = {
        p.name: digest(p)
        for p in sorted(TRAIN.iterdir())
        if p.suffix in (".bin", ".npy", ".npz")
    }
    put(TRAIN / "inputs.json", json.dumps(info, indent=2).encode())


if __name__ == "__main__":
    prepare()
