"""Check the new samples by scoring every interior byte pair in NumPy.

The Rust scan starts at a cell and finds its one chosen sub-block. Here
we start with every block and discard the losers at each successive level.
"""

import functools

import numpy as np
from boundary_labels import OUT
from profiles import PROFILES

SCALE = 65536
NAMES = ("grid_fast", "grid_four", "grid_full", "grid_half", "grid_quarter")


def phases(pairs, small):
    """The full-density intervals end at 2 or 4 KiB of interiors."""
    step = 1024 if small else 2048
    depth = 0
    while pairs >= 2 * step:
        depth += 1
        step *= 2
        if not small and depth in (2, 3):
            step *= 2
    return depth, max(0, (pairs - step) * SCALE // step)


def mix(x):
    x = x.astype(np.uint32)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def weights(block, depth, blend):
    """Select from absolute positions at each level, including a partial tail."""
    alive = np.ones(len(block), bool)
    weight = np.empty(len(block), np.int64)
    x = block
    for step in range(int(depth.max()) + 1):
        survivor = (x % 2) == (mix(x // 2) >> 31)
        here = depth == step
        weight[here] = SCALE + np.where(survivor[here], blend[here], -blend[here])
        alive &= (depth <= step) | survivor
        x = x // 2
    weight[~alive] = 0
    return weight


@functools.cache
def tables(i):
    name = PROFILES[i][0]
    base = np.memmap(OUT / f"machine-corrected-{name}.bin", mode="r", dtype="u1")
    extra = np.memmap(OUT / f"machine-delta-{name}.bin", mode="r", dtype="u1")
    assert base.size == (1 << 24) + (1 << 20) and extra.size == 1 << 22
    return (
        base[: 1 << 24],
        base[1 << 24 :].view("i1"),
        extra[::2],
        extra[1::2].view("i1"),
    )


class Positions:
    """One bounded batch of unabridged inputs and independent window masks."""

    def __init__(self, seq):
        # Begin the first pair two bytes before the actual string.
        # Read eight bytes for every position and retain only the low six.
        # Padding the two ends uses the sentinel value from training.
        self.length = np.array([len(s) for s in seq], np.int64)
        assert self.length.min() >= 136 and self.length.max() <= 1 << 20
        count = (self.length + 1) // 2
        self.start = count.cumsum() - count
        self.pairs = (self.length - 6) // 2
        row = np.repeat(np.arange(len(seq)), count)
        pos = np.arange(len(row)) - self.start[row]
        off = (self.length + 9).cumsum() - (self.length + 9)
        data = b"".join(b"\xff\xff" + s + b"\xff" * 7 for s in seq)
        view = np.ndarray((len(data) - 7,), buffer=data, dtype="<u8", strides=(1,))
        word = view[off[row] + 2 * pos] & np.uint64(0xFFFFFFFFFFFF)
        key = (word >> 8).astype(np.uint32)
        self.triple = key & 0xFFFFFF
        self.four = (key * np.uint32(0x9E3779B9)) >> 12
        hashed = word * np.uint64(0x9E3779B97F4A7C15)
        self.six = hashed >> 43
        self.tag = (hashed >> 35).astype("u1")
        self.ends = (pos == 0) | (pos > self.pairs[row])
        assert np.array_equal(self.sum(~self.ends), self.pairs)
        index = np.maximum(pos - 1, 0) // 16
        self.first = index < 4
        self.rates = {}
        # The detail rule works on absolute positions before thinning.
        for r in (2, 4):
            pick = mix((index // r) ^ 0xB1EC9F01) % r
            self.rates[r] = np.where(self.first, 1, np.where(index % r == pick, r, 0))
        self.plans = {}
        for small in (False, True):
            d, t = np.array([phases(int(n), small) for n in self.pairs], np.int64).T
            w = weights(index, d[row], t[row])
            w[self.ends] = 0
            mass = self.sum(w)
            read = self.sum(w > 0)
            assert (mass > 0).all()
            assert (read <= (2048 if small else 16384)).all()
            self.plans[small] = (w, mass, 2 * read)

    def sum(self, values):
        return np.add.reduceat(values, self.start, dtype=np.int64)

    def predict(self, i, only_four=False):
        triple, pair, tags, residual = tables(i)
        base = triple[self.triple].astype(np.int64) - 64
        four = 2 * pair[self.four].astype(np.int64)
        delta = four + np.where(tags[self.six] == self.tag, residual[self.six], 0)
        ends = self.sum(np.where(self.ends, base + delta, 0))
        fast = base + np.where(self.first, delta, four)

        def estimate(local, small=False):
            weight, mass, _ = self.plans[small]
            num = self.sum(weight * local) * self.pairs
            signed = np.sign(num) * (abs(num) // mass)
            return np.clip((ends + signed + 32) // 64, 1, self.length)

        result = {"grid_four": estimate(fast)}
        if not only_four:
            result.update(
                grid_fast=estimate(fast, True),
                grid_full=estimate(base + delta),
                grid_half=estimate(base + self.rates[2] * delta),
                grid_quarter=estimate(base + self.rates[4] * delta),
            )
        return result


def batches(texts):
    indices = []
    rows = []
    total = 0
    for j, text in enumerate(texts):
        b = text.encode()
        if len(b) < 136:
            continue
        indices.append(j)
        rows.append(b)
        total += len(b)
        if total >= 1 << 20:
            yield np.array(indices), Positions(rows)
            indices = []
            rows = []
            total = 0
    if rows:
        yield np.array(indices), Positions(rows)


def same_scalar(s):
    return (ord(s[0]) < 0x10000 or 0x1F000 <= ord(s[0]) < 0x1FC00) and s == s[0] * len(
        s
    )


def verify(texts, rows, only_four=False):
    """Use the old full scorer for tiny inputs and exact repeated-run shortcuts."""
    methods = ("grid_four",) if only_four else NAMES
    assert rows and texts and all(texts)
    short = np.array([len(t.encode()) < 136 for t in texts])
    runs = np.array([same_scalar(t) for t in texts])
    numbers = np.array([t.isascii() and t.isdigit() for t in texts])
    masks = {}
    for i, p in rows.items():
        bypass = short | runs
        if PROFILES[i][0] not in ("glm4", "glm5"):
            bypass = bypass | numbers
        masks[i] = bypass
        for k in methods:
            np.testing.assert_array_equal(p[k][bypass], p["next_balanced"][bypass])
    checked = 0
    total = 0
    scans = {False: [], True: []}
    for indices, pos in batches(texts):
        total += len(indices)
        for small, (_, _, read) in pos.plans.items():
            scans[small].extend(map(int, read))
        for i, p in rows.items():
            keep = ~masks[i][indices]
            checked += int(keep.sum())
            pred = pos.predict(i, only_four)
            for k in methods:
                np.testing.assert_array_equal(
                    p[k][indices[keep]], pred[k][keep], err_msg=f"{PROFILES[i][0]} {k}"
                )
    assert total + int(short.sum()) == len(texts)
    return {
        "scorers": list(methods),
        "inputs": len(texts),
        "families": len(rows),
        "literal": checked,
        "previous_full_or_runs": len(texts) * len(rows) - checked,
        "max_small_sample": max(scans[True], default=0),
        "max_large_sample": max(scans[False], default=0),
    }
