"""Compress learned five-byte residuals to four bits with a per-profile dictionary."""

import argparse

import numpy as np
from build import put
from cache_lab import LAB, TRAIN


def counts():
    win = np.load(TRAIN / "windows.npy", mmap_mode="r")
    index = (((win & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)) >> 44).astype("u4")
    return np.bincount(index, minlength=1 << 20)


def pack(raw, freq):
    values = np.frombuffer(raw, "u1", offset=65536)
    assert len(values) == len(freq)
    weight = np.bincount(values, np.sqrt(freq + 1.0), minlength=256)
    grid = np.arange(256)

    # Exactly minimize weighted squared distortion for a 16-level monotonic code.
    def sum_range(v):
        a = np.r_[0, np.cumsum(v)]
        return np.maximum(0, a[None, :] - a[:, None])

    w = sum_range(weight)
    first = sum_range(weight * grid)
    second = sum_range(weight * grid**2)
    representative = np.rint(first / np.maximum(1, w))
    cost = second - 2 * representative * first + representative**2 * w
    cost[np.tril_indices(len(cost))] = np.inf
    best = np.r_[0, np.full(256, np.inf)]
    path = []
    for _ in range(16):
        c = best[:, None] + cost
        best = c.min(axis=0)
        path.append(c.argmin(axis=0))
    levels = np.zeros(16, "u1")
    mapping = np.zeros(256, "u1")
    last = 256
    for k in range(15, -1, -1):
        left = path[k][last]
        levels[k] = representative[left, last]
        mapping[left:last] = k
        last = left
    assert last == 0
    z = mapping[values]
    return levels.tobytes() + (z[::2] | (z[1::2] << 4)).tobytes()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    ap.add_argument("ids", type=int, nargs="+")
    args = ap.parse_args()
    freq = counts()
    folder = LAB / "scores" / args.folder
    for i in args.ids:
        raw = (folder / f"p16+d20-{i}.bin").read_bytes()
        data = pack(raw, freq)
        put(folder / f"nibble-{i}.bin", data)
        print(i, (np.frombuffer(data, "u1", count=16).astype(int) - 128).tolist())
