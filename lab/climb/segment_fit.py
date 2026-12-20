"""Distill training-only token starts into counts for short, frequent spans.

Each segment runs from an ASCII space up to the next one, except the first
which can start at any byte. Include the leading space. Training and counting
share one hash. A direct-mapped slot retains its most frequent candidate, with
the larger fingerprint winning ties. A zero count denotes a miss.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from build import HERE, OUT, PROJECT, put

sys.path.insert(0, str(PROJECT / "lab"))
import v3_fit as fit

DEST = OUT / "word_counts"
SIZES = (16, 17, 18, 20)


def keys(texts):
    """Vectorize the same first-eight and last-eight loads as the Rust code."""
    buf = b"".join(texts)
    lengths = np.array(list(map(len, texts)), np.int32)
    assert lengths.min() > 0 and len(buf) < 2**31
    starts = np.cumsum(lengths, dtype=np.int32) - lengths
    cuts = np.frombuffer(buf, "u1") == 32
    cuts[starts] = True
    begin = np.flatnonzero(cuts).astype("i4")
    end = np.append(begin[1:], np.int32(len(buf)))
    size = end - begin
    words = np.ndarray((len(buf) + 1,), "<u8", buf + b"\0" * 8, strides=(1,))
    take = np.minimum(size, 8)
    mask = np.uint64(0xFFFFFFFFFFFFFFFF) >> (64 - 8 * take).astype("u8")
    left = words[begin] & mask
    right = words[end - take] & mask
    rotation = (right << 23) | (right >> 41)
    x = left ^ rotation ^ (size.astype("u8") * np.uint64(0xD6E8FEB86659FD93))
    h = x * np.uint64(0x9E3779B97F4A7C15)
    return starts, begin, size, h ^ (h >> 31)


def write(path: Path, raw, check):
    if check:
        assert path.read_bytes() == raw, path
    else:
        put(path, raw)
    return hashlib.sha256(raw).hexdigest()


def train(check):
    texts, _, _, _, spans = fit.load_calibration()
    starts, begin, size, hashes = keys(texts)
    ntexts = len(texts)
    del texts
    # Each short candidate has all of its bytes represented, even when the
    # first and last eight overlap. Never hash an arbitrary-length middle.
    keep = size <= 16
    vocab, index, freq = np.unique(
        hashes[keep], return_inverse=True, return_counts=True
    )
    del hashes, size
    lens = np.diff(np.append(np.searchsorted(begin, starts), len(begin)))
    assert len(vocab) < 2**32 and freq.max() < 2**31
    priorities = (freq << 32) | np.arange(len(vocab))
    address = {}
    shared = {}
    for bits in SIZES:
        slot = (vocab >> (64 - bits)).astype("i4")
        best = np.zeros(1 << bits, "i8")
        np.maximum.at(best, slot, priorities)
        selected = best[slot] == priorities
        address[bits] = slot, selected
        if bits != 20:
            # One 16-byte entry holds a 24-bit tag and 26 four-bit counts.
            shared[bits] = np.zeros((1 << bits, 16), np.uint8)
            tag = ((vocab[selected] >> 20) & 0xFFFFFF).astype("<u4")
            shared[bits][slot[selected], :3] = tag.view("u1").reshape(-1, 4)[:, :3]
    meta = {
        "training_texts": ntexts,
        "segments": len(begin),
        "distinct": len(vocab),
        "profiles": {},
        "shared": {},
    }
    print(ntexts, len(begin), len(vocab), flush=True)
    for i in fit.EXACT:
        family = fit.PROFILES[i][0]
        mask, ok = spans(i)
        target = np.zeros(len(vocab), np.uint32)
        if ok.any():
            valid = np.repeat(ok, lens)[keep]
            counts = np.add.reduceat(mask, begin)[keep]
            den = np.bincount(index, valid)
            num = np.bincount(index, counts * valid)
            y = np.floor(num / np.maximum(1, den) + 0.5).astype("u4")
            consistent = np.bincount(index, valid & (counts == y[index]))
            use = (den > 0) & (y > 0) & (y <= 16) & (consistent * 10 >= 9 * den)
            target[use] = y[use]
            del counts, valid
        for bits, buf in shared.items():
            slot, selected = address[bits]
            hits = selected & (target <= 15)
            buf[slot[hits], 3 + i // 2] |= (target[hits] << (4 * (i % 2))).astype("u1")
        slot, selected = address[20]
        hits = selected & (target != 0)
        single = np.zeros(1 << 20, "<u4")
        tag = ((vocab[hits] >> 20) & 0xFFFFFF).astype("<u4")
        single[slot[hits]] = tag | (target[hits] << 24)
        digest = write(DEST / f"{family}.bin", single.tobytes(), check)
        meta["profiles"][family] = {"populated": int(hits.sum()), "sha256": digest}
        print(family, int(hits.sum()), digest, flush=True)
    for bits, buf in shared.items():
        digest = write(DEST / f"shared-{bits}.bin", buf.tobytes(), check)
        meta["shared"][bits] = digest
        print(bits, digest, flush=True)
    write(
        HERE / "segment_parameters.json",
        (json.dumps(meta, indent=2) + "\n").encode(),
        check,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Use checks")
    train(parser.parse_args().check)
