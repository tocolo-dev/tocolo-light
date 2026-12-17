"""Four bytes per lookup. Model two full inner bytes and compressed edges.

Only calibration texts, their physical start masks and reference counts
reach the fit. All held-out scores are calculated in a different process.
"""

import argparse
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from boundary_fit import hash32, solve, write
from boundary_labels import PROFILES_USED
from boundary_profiles import OTHER
from profiles import PROFILES
from stride_fit import START
from world_fit import calibration


@dataclass(frozen=True)
class Layout:
    bits: int
    low: bool = False
    patch: int = 0

    @property
    def size(self):
        return 1 << (16 + 2 * self.bits)

    @property
    def side(self):
        return 256 << self.bits

    @property
    def slots(self):
        return 1 << self.patch if self.patch else 0

    def index(self, word):
        # The middle 16 bits survive intact. Take the most significant
        # bits of the leading byte and either end of the trailing byte.
        a = (word >> (8 - self.bits)) & ((1 << (16 + self.bits)) - 1)
        d = (
            (word >> 24) & ((1 << self.bits) - 1)
            if self.low
            else word >> (32 - self.bits)
        )
        return a | (d << (16 + self.bits))

    def components(self, index):
        return (
            index & (self.side - 1),
            (index >> self.bits) & 65535,
            index >> (8 + self.bits),
        )


LAYOUTS = {
    "high": Layout(4),
    "middle": Layout(4, low=True),
    "mini": Layout(2),
    "patch": Layout(2, patch=20),
}


def blocks(texts):
    n = np.asarray(list(map(len, texts)), dtype=np.int32)
    assert n.min() > 0
    ptr = np.zeros(len(n) + 1, np.int32)
    ((n + 3) // 4).cumsum(out=ptr[1:])
    pad = (b"", b"\xff\xff\xff", b"\xff\xff", b"\xff")
    words = np.frombuffer(b"".join(b + pad[len(b) & 3] for b in texts), "<u4")
    assert len(words) == ptr[-1]
    return words, n, ptr


def labels(mask, n, ptr):
    """Model the token starts at positions 0 and 1 together, then 2 and 3."""
    positions = (np.cumsum(n, dtype=np.int32) - n - 4 * ptr[:-1]).repeat(np.diff(ptr))
    positions += 4 * np.arange(ptr[-1], dtype=np.int32)
    padded = np.append(mask, np.zeros(3, np.float32))
    a, b, c, d = (padded[positions + j] for j in range(4))
    last = ptr[1:] - 1
    b[last[n % 4 == 1]] = 0
    c[last[(n % 4 == 1) | (n % 4 == 2)]] = 0
    d[last[n % 4 != 0]] = 0
    a[ptr[:-1]] -= START
    return a + b, c, d


def matrix(layout, words, ptr):
    raw = layout.index(words)
    cols = list(layout.components(raw))
    active, idx = np.unique(raw, return_inverse=True)
    cols.append(idx)
    widths = [layout.side, 65536, layout.side, len(active)]
    if layout.patch:
        cols.append(hash32(words) >> (32 - layout.patch))
        widths.append(layout.slots)

    def sparse(key, width):
        x = sp.csr_matrix(
            (np.ones(len(key), np.float32), key.copy(), ptr.copy()),
            shape=(len(ptr) - 1, width),
        )
        x.sum_duplicates()
        assert x.sum(dtype=np.float64) == len(words)
        return x

    keys = [np.asarray(k, dtype=np.int32) for k in cols]
    design = sp.hstack(
        [sparse(k, v) for k, v in zip(keys, widths, strict=True)], format="csr"
    )
    return design, keys, widths, active


def anchor(keys, widths, y):
    def rates(k, width, t, mass):
        return np.bincount(k, t, minlength=width) / (
            np.bincount(k, minlength=width) + mass
        )

    # Every valid two-byte context in the table is backed by observations
    # when available. Give novel contexts a weak prior per predicted byte.
    initial = []
    for k, width, t in zip(keys[:3], widths[:3], y, strict=True):
        mean = t.mean(dtype=np.float64)
        count = np.bincount(k, minlength=width)
        initial.append((np.bincount(k, t, minlength=width) + mean) / (count + 1))
    residual = sum(y) - sum(v[k] for k, v in zip(keys[:3], initial, strict=True))
    for j, mass in zip(range(3, len(keys)), (3, 6)):
        delta = rates(keys[j], widths[j], residual, mass)
        initial.append(delta)
        if j + 1 < len(keys):
            residual -= delta[keys[j]]
    return np.concatenate(initial).astype(np.float32)


def quantize(layout, coef, active, widths):
    a, b, c, d, *extra = np.split(coef, np.cumsum(widths)[:-1])
    table = np.empty(layout.size, dtype="u1")
    for left in range(0, len(table), 1 << 20):
        right = left + (1 << 20)
        x, y, z = layout.components(np.arange(left, right, dtype=np.uint32))
        q = a[x] + b[y] + c[z]
        begin, end = np.searchsorted(active, [left, right])
        q[active[begin:end] - left] += d[begin:end]
        table[left:right] = np.clip(np.rint(q * 64) + 32, 0, 255)
    patch = b""
    if extra:
        patch = np.clip(np.rint(extra[0] * 32), -128, 127).astype("i1").tobytes()
    return table.tobytes() + patch


def train(name, check, pilot):
    (texts, truth, weights), masks = calibration()
    layout = LAYOUTS[name]
    words, n, ptr = blocks(texts)
    x, keys, widths, active = matrix(layout, words, ptr)
    print(name, len(words), widths, flush=True)
    del words
    penalty = np.repeat(
        np.asarray([0.6, 0.9, 0.6, 1.2, 1.5][: len(keys)], np.float32), widths
    )
    x.data *= weights.repeat(np.diff(x.indptr))
    for group in ((0, 5, 8, 11),) if pilot else (PROFILES_USED, OTHER):
        initial = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            starts = labels(mask, n, ptr)
            totals = np.add.reduceat(sum(starts), ptr[:-1]) + START
            np.testing.assert_array_equal(totals[valid], truth[valid, i])
            current = keys
            if not valid.all():
                ok = valid.repeat(np.diff(ptr))
                starts = tuple(v[ok] for v in starts)
                current = [k[ok] for k in keys]
            initial[:, j] = anchor(current, widths, starts)
        y = (truth[:, group] - START) * weights[:, None]
        coeff = initial + solve(x, y - x @ initial, penalty)
        for i, c in zip(group, coeff.T, strict=True):
            tag = ("pilot4-" if pilot else "four-") + name
            write(tag, PROFILES[i][0], quantize(layout, c, active, widths), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("layout", nargs="+", choices=LAYOUTS)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--pilot", action="store_true")
    options = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for layout in options.layout:
        train(layout, options.check, options.pilot)
