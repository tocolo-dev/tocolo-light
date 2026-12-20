"""Compare 2, 3 and 4 fingerprints in a single 64-bit word-table load."""

import argparse
import json

import numpy as np
from book_fit import fit_counts, vocab
from build import put
from cache_lab import GROUPS, LAB, csv_out
from segment_fit import keys

# Import the calibration library after segment_fit sets its checkout path.
# isort: split
import v3_fit as fit

TABLES = LAB / "tags"
LANES = {2: 28, 3: 17, 4: 12}


def build():
    texts, _, _, _, spans = fit.load_calibration()
    info = vocab(texts)
    del texts
    h, count = info[2], info[4]
    slot = (h >> 47).astype("i4")
    order = np.lexsort((np.arange(len(slot))[::-1], -count, slot))
    row = slot[order]
    first = np.r_[True, row[1:] != row[:-1]]
    pos = np.arange(len(row))
    rank = pos - np.maximum.accumulate(first * pos)
    sel = order[rank < 4]
    where = (slot[sel], rank[rank < 4])
    raw = np.zeros((1 << 17, 4), "<u8")
    raw[where] = h[sel]
    TABLES.mkdir(exist_ok=True)
    np.save(TABLES / "hashes.npy", raw)
    for i in fit.EXACT:
        if i == 13:
            tmp = np.load(LAB / "totals/ranked.npz")
            np.testing.assert_array_equal(h, tmp["h"])
            q = np.rint(tmp["prior"])
            k = np.where((count >= 2) & (q >= 1) & (q <= 15), q, 0).astype("u2")
        else:
            k = fit_counts(*spans(i), info)
        codes = np.zeros((1 << 17, 4), "<u8")
        codes[where] = k[sel]
        np.save(TABLES / f"counts-{i}.npy", codes.astype("u1"))
        for lanes, bits in LANES.items():
            packed = np.zeros(1 << 17, "<u8")
            for j in range(lanes):
                tag = (raw[:, j] >> 20) & ((1 << bits) - 1)
                code = codes[:, j]
                v = np.where(code > 0, (code << bits) | tag, 0)
                packed |= v << (j * (bits + 4))
            if lanes == 4:
                baseline = (
                    LAB / "totals/ranked-19-50-2.bin"
                    if i == 13
                    else LAB / f"books/{i}-19-4.bin"
                )
                assert baseline.read_bytes() == packed.tobytes()
            put(TABLES / f"dict-{i}-{lanes}.bin", packed.tobytes())
        print("checked", i, flush=True)


def dev_inputs():
    for g in GROUPS:
        yield ("short", g)
    for g in ("repeat_commands", "repeat_mixed"):
        yield ("repeat", g)


def score(hit, count, scale, main, splits, lengths, short, no_runs):
    c = np.where(hit, count * 128, scale)
    estimate = main.copy()
    y = np.clip((np.add.reduceat(c, splits) + 64) >> 7, 1, lengths[short])
    estimated = estimate[short]
    estimated[no_runs] = y[no_runs]
    estimate[short] = estimated
    return estimate


def summarize():
    from labels import EXACT, group_counts, inputs

    folder = LAB / "thermal-trials"
    raw = np.load(TABLES / "hashes.npy")
    report = []
    for j, (tag, g) in enumerate(dev_inputs()):
        texts = [s.encode() for f in inputs(g) for s in json.loads(f.read_bytes())]
        lengths = np.array(list(map(len, texts)))
        short = (lengths > 0) & (lengths <= 128)
        t = [s for s, k in zip(texts, short, strict=True) if k]
        starts, begin, size, h = keys(t)
        slot = (h >> 47).astype("i4")
        splits = np.searchsorted(begin, starts)
        end = np.r_[splits[1:] - 1, len(begin) - 1]
        buf = b"\xff" * 5 + (b"\xff" * 5).join(t) + b"\xff" * 10
        data = np.ndarray((len(buf) - 7,), "<u8", buf, strides=(1,))
        idx = np.arange(sum(map(len, t))) + np.repeat(
            5 * np.arange(len(t)), lengths[short]
        )
        w = data[idx + 3]
        pair = ((w >> 8) & 65535).astype("i4")
        cell = (((w & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)) >> 44).astype("i4")
        no_runs = np.array(
            [
                not (s.isdigit() or s == s[:1] * len(s) or len(set(s.decode())) == 1)
                for s in t
            ]
        )
        for i in EXACT:
            expected = group_counts(tag, i, g)["y"]
            arch = np.load(folder / f"counts/{i}.npz")
            lo, hi = arch["slices"][j : j + 2]
            main = arch["main"][lo:hi]
            weights = np.fromfile(LAB / f"scores/ranked/p16+d20-{i}.bin", "u1")
            per = weights[pair].astype("i4") + weights[65536 + cell] - 192
            scale = np.add.reduceat(per, begin)
            scale[end] += 64
            values = np.load(TABLES / f"counts-{i}.npy")
            for lanes, bits in LANES.items():
                mask = (1 << bits) - 1
                tags = np.where(values > 0, (raw >> 20) & mask, 0)
                match = tags[slot, :lanes] == ((h >> 20) & mask)[:, None]
                pick = match.argmax(axis=1)
                count = values[slot, pick].astype("i4")
                hit = (size <= 16) & match.any(axis=1) & (count > 0)
                false = hit & (raw[slot, pick] != h)
                args = (count, scale, main, splits, lengths, short, no_runs)
                calc = score(hit, *args)
                if lanes == 4:
                    np.testing.assert_array_equal(calc, main)
                perfect = score(hit & ~false, *args)
                effect = np.abs(calc - perfect)
                err = np.abs(calc - expected)
                report.append(
                    {
                        "profile": i,
                        "group": g,
                        "lanes": lanes,
                        "bits": bits,
                        "n": len(main),
                        "segments": len(size),
                        "hits": int(hit.sum()),
                        "false": int(false.sum()),
                        "changed": int((effect > 0).sum()),
                        "max_change": int(effect.max()),
                        "tokens": int(expected.sum()),
                        "absolute": int(err.sum()),
                        "wape": round(100 * err.sum() / expected.sum(), 6),
                    }
                )
    csv_out("tag_errors.csv", report, TABLES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    {"build": build, "report": summarize}[p.parse_args().op]()
