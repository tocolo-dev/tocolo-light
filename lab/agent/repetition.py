"""Screen low-cost repetition warnings. Never use them as proof that a request fits."""

import collections

import agent_counts as ac
import confirm
import numpy as np
import residual_eval
from cache_lab import csv_out
from traces import REPORT

PANELS = {"first": ac.FIRST, "second": confirm.NEXT, "third": residual_eval.PANEL}
PROFILES = (0, 5, 8, 11)
MASK = (1 << 64) - 1


def diagnose(s):
    b = s.encode()
    n = len(b)
    assert n >= 32
    probes = 32
    # A fixed number of equally spaced windows with a different phase in
    # successive intervals. Use only the new turn, never the known count.
    x = [
        ((n - 31) * ((j << 16) + (((j + 1) * 0x9E3779B9 & 0xFFFFFFFF) >> 16))) >> 21
        for j in range(probes)
    ]
    words = [b[p : p + 8] for p in x]
    assert all(len(w) == 8 for w in words)

    def equal(stride):
        return sum(
            w == b[p + stride : p + stride + 8] for w, p in zip(words, x, strict=True)
        )

    flags = {"never": False}
    for size in (8192, 16384, 24576, 32768):
        flags[f"bytes_{size}"] = n >= size
    for width in (4, 8, 16):
        count = equal(width)
        for threshold in (1, 2, 4, 8):
            flags[f"adj{width}_{threshold}"] = count >= threshold
    hits = sum(
        any(w == b[p + d : p + d + 8] for d in (4, 8, 16))
        for w, p in zip(words, x, strict=True)
    )
    for threshold in (1, 2, 4, 8):
        flags[f"any_{threshold}"] = hits >= threshold
    # Exact and approximate occupancy of the sampled eight-byte words.
    dup = probes - len(set(words))
    top = collections.Counter(words).most_common(1)[0][1]
    for cut in (3, 4, 6, 8, 12):
        flags[f"dup_{cut}"] = dup >= cut
        flags[f"mode_{cut}"] = top >= cut
    for bits in (6, 7):
        slots = {
            (int.from_bytes(w, "little") * 0x9E3779B97F4A7C15 & MASK) >> (64 - bits)
            for w in words
        }
        for cut in (8, 10, 12, 14):
            flags[f"bits{bits}_{cut}"] = probes - len(slots) >= cut
    # Longer logs can repeat a line with variations while no two
    # adjacent words match. Compare distinct four-byte sequences in
    # 512 staggered probes to a fixed-size bit set.
    active = 256
    if n >= 8192:
        occupied = 0
        for j in range(512):
            phase = (((j + 1) * 0x9E3779B9) & 0xFFFFFFFF) >> 16
            at = ((n - 3) * ((j << 16) + phase)) >> 25
            word = int.from_bytes(b[at : at + 4], "little")
            slot = ((word * 0x9E3779B97F4A7C15) & MASK) >> 56
            occupied |= 1 << slot
        active = occupied.bit_count()
    for size in (8192, 16384, 24576):
        for cutoff in (150, 160, 170, 176, 180, 192):
            flags[f"spread{size}_{cutoff}"] = n >= size and active <= cutoff
    return flags


def masks(texts):
    checks = [[diagnose(s) for s in row[1:]] for row in texts]
    return {k: np.array([[r[k] for r in row] for row in checks]) for k in checks[0][0]}


def score(texts, flags, values):
    amounts = np.array([[len(s.encode()) for s in row] for row in texts])
    sizes = amounts[:, 1:]
    request = np.cumsum(amounts, axis=1)[:, 1:]
    assert flags.shape == sizes.shape
    y = np.stack([v["truth"] for v in values])
    p = np.stack([v["rolling"] for v in values])
    assert all(np.array_equal(v["hf_add"], v["truth"]) for v in values)
    change = np.diff(y)
    err = np.diff(p) - change
    missing = -err
    severe = (missing >= 512) & (missing > change * 0.1)
    kept = np.where(flags, 0, err)
    # Restart at the actual request count on every flag, to remove
    # accumulated drift. The next step may differ by one token due to
    # rounding, so treat this row as a planning approximation only.
    running = np.zeros_like(err)
    for j in range(err.shape[-1]):
        running[:, :, j] = np.where(
            flags[:, j], 0, err[:, :, j] + (running[:, :, j - 1] if j else 0)
        )
    return {
        "turns": int(flags.size),
        "flagged": int(flags.sum()),
        "flagged_input_bytes": int(sizes[flags].sum()),
        "addition_bytes": int(sizes.sum()),
        "recount_bytes": int(request[flags].sum()),
        "big_misses": int((missing >= 512).sum()),
        "caught_big": int(((missing >= 512) & flags).sum()),
        "severe": int(severe.sum()),
        "caught_severe": int((severe & flags).sum()),
        "worst_under_after": int(-kept.min()),
        "under10_after": int((kept * 10 < -change).sum()),
        "abs_error": int(abs(kept).sum()),
        "tokens": int(change.sum()),
        "estimated_reset_error": int(abs(running).sum()),
        "total_tokens": int(y[:, :, 1:].sum()),
    }


def main():
    rows = []
    for name, panel in PANELS.items():
        texts = panel.episodes()
        values = [ac.read(i, panel) for i in PROFILES]
        for k, flags in masks(texts).items():
            rows.append({"panel": name, "rule": k, **score(texts, flags, values)})
        print("checked", name, len(texts), flush=True)
    csv_out("repetition.csv", rows, REPORT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
