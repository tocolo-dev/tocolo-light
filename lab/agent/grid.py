"""Screen fixed sampling budgets using independent integer arithmetic."""

import argparse

import agent_counts as ac
import numpy as np
from cache_lab import LAB, csv_out
from labels import PROFILES
from recount import phase
from traces import REPORT, STEPS, episodes
from truth import MODELS

LIMITS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
WIDTHS = (8, 16, 32, 64, 128, 256)


def frames(data, which):
    for row in data:
        if which == "whole":
            yield b"", "".join(row).encode(), 0
        elif which == "seed":
            yield b"", row[0].encode(), 0
        else:
            tail = row[0].encode()
            total = len(tail)
            for addition in row[1:]:
                chunk = addition.encode()
                yield tail[-3:], chunk, total % 2
                tail = chunk
                total += len(chunk)


def points(data, which):
    # Each square of the grid uses identical end contributions. Sampling
    # only changes which of the interior two-byte centers are scored.
    first, previous, interior, last, sizes = [], [], [], [], []
    for tail, chunk, offset in frames(data, which):
        assert len(chunk) > 128 and len(set(chunk)) > 10
        buf = (tail or b"\xff" * 3) + chunk + b"\xff" * 3
        windows = np.ndarray((len(buf) - 3,), "<u4", buf, strides=(1,))
        n = len(chunk)
        mid = (n - offset - 6) // 2
        start = offset + 4
        first.append(windows[offset + 2])
        if tail:
            first[-1] = [first[-1], windows[offset]]
            old = tail[offset:] + b"\xff" * (1 + offset)
            previous.append(int.from_bytes(old, "little"))
        interior.append(windows[start : start + 2 * mid : 2])
        last.append(windows[start + 2 * mid : n + 2 : 2])
        sizes.append(n)
    return (
        np.array(sizes),
        np.array(first, dtype="u4"),
        np.array(previous, dtype="u4"),
        interior,
        last,
    )


def prepare(i, geometry, pack=None):
    n, first, old, mids, tails = geometry
    ac.pack(i)
    path = pack or LAB / "plain" / (PROFILES[i][0] + "-plain128.tlp")
    raw = path.read_bytes()[8:]
    a = np.frombuffer(raw, "u1", 65536)
    b = np.frombuffer(raw, "i1", 65536, offset=65536)

    def score(x):
        return a[x & 65535].astype("i4") - 64 + b[(x * np.uint32(0x9E3779B9)) >> 16]

    ends = score(first).astype("i8")
    if len(old):
        ends = ends.sum(axis=1) - score(old)
    ends += np.array([score(x).sum() for x in tails])
    size = np.array(list(map(len, mids)))
    ptr = np.r_[0, size.cumsum()[:-1]]
    # One cumulative sum for all raw pair scores. Never part of timed Rust.
    sums = np.empty(1 + size.sum(), dtype="i8")
    sums[0] = 0
    np.cumsum(score(np.concatenate(mids)), out=sums[1:])
    return n, size, ptr, ends, sums


def units(plan, limit=None, width=32, placement="strata"):
    _, size, base, ends, sums = plan
    total = sums[base + size] - sums[base]
    if limit is None:
        return total + ends
    take = np.broadcast_to(np.asarray(limit) // 2, size.shape)
    for count in np.unique(take):
        mask = (take == count) & (size > count)
        if not mask.any():
            continue
        bins = int(count * 2 // width)
        assert 1 <= bins <= 512 and width * bins == count * 2
        stride = width // 2
        k = np.arange(bins, dtype=np.int64)[None, :]
        if placement == "strata":
            phases = np.array([phase(j + 1) for j in range(bins)])
        elif placement == "middle":
            phases = 32768
        elif placement == "reverse":
            # Midpoint of each sub-interval, assigned in bit-reversed order.
            assert bins & (bins - 1) == 0
            phases = np.array(
                [int(f"{j:016b}"[::-1], 2) + 32768 // bins for j in range(bins)]
            )
        elif placement == "golden":
            phases = ((k + 1) * 0x9E3779B9 & 0xFFFFFFFF) >> 16
        else:
            raise ValueError(placement)
        position = 65536 * k + phases
        start = (size[mask, None] - count) * position // (65536 * bins)
        ptr = base[mask, None] + stride * k + start
        sample = (sums[ptr + stride] - sums[ptr]).sum(axis=1)
        product = sample * size[mask]
        total[mask] = np.sign(product) * (abs(product) // count)
    return total + ends


def predict(plan, y, which, *args):
    scores = units(plan, *args)
    if which == "advance":
        return y[:, 0, None] + (scores.reshape(-1, STEPS).cumsum(axis=1) + 32) // 64
    return np.clip((scores + 32) // 64, 1, plan[0])


def compare(i, panel, counts, plan):
    y = counts["truth"]
    targets = y[:, -1] if panel == "whole" else np.diff(y)
    exact = predict(plan, y, panel)
    if panel == "whole":
        np.testing.assert_array_equal(exact, counts["scan"][:, -1])
        cap = np.where(plan[0] < 32768, 4096, np.where(plan[0] < 131072, 8192, 16384))
        for k, b in (("pair", cap), ("half", cap // 2)):
            np.testing.assert_array_equal(predict(plan, y, panel, b), counts[k][:, -1])
    else:
        np.testing.assert_array_equal(exact, counts["rolling"][:, 1:])
    for limit in LIMITS:
        for width in WIDTHS:
            if width > limit or limit // width > 512:
                continue
            for placement in ("strata", "middle"):
                p = predict(plan, y, panel, limit, width, placement)
                v = p if panel == "whole" else np.diff(p, axis=1, prepend=y[:, 0, None])
                yield {
                    "profile": i,
                    "operation": panel,
                    "payload": limit,
                    "width": width,
                    "placement": placement,
                    "avg_scored_bytes": round(
                        float(np.minimum(plan[1] * 2, limit).mean()), 1
                    ),
                    "total_wape_pct": ac.stats(y[:, 1:], p)["wape_pct"]
                    if panel == "advance"
                    else "",
                    **ac.stats(targets, v),
                }


def run():
    rows = []
    data = episodes()
    for panel in ("whole", "advance"):
        geo = points(data, panel)
        for i in MODELS:
            plan = prepare(i, geo)
            rows.extend(compare(i, panel, ac.read(i), plan))
            print("checked", panel, i, flush=True)
    csv_out("grid.csv", rows, REPORT)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    run()
