"""Model distinct scoring addresses on the seventh draw. No timing or cache counters."""

import json

import numpy as np
import recount
import stand
import stand_inputs
from cache_lab import LAB, OUT, csv_out
from labels import PROFILES

PROFILE = 0  # Addresses for the ordinary path do not depend on profile.
MULT = np.uint32(0x9E3779B9)


def tables(method):
    family = PROFILES[PROFILE][0]
    if method == "segmented":
        file, base = OUT / f"packs/{family}.tlw", 1 << 24
    elif method == "compact":
        file, base = LAB / f"packs/{family}.tlc", 1 << 16
    else:
        file, base = (
            stand.PACKS / stand.filename(PROFILE, method),
            stand.dimensions(method)[0],
        )
    return np.fromfile(file, dtype="u1", offset=8), base


def addresses(method, windows):
    word = (windows >> 8).astype("u4")
    if method == "segmented":
        corr = ((word * MULT) >> 12) << 4 | (windows.astype("u4") & 15)
        return [word & 0xFFFFFF, (1 << 24) + corr]
    if method == "compact":
        key = (windows & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)
        return [word & 65535, (1 << 16) + (key >> 44).astype("u4")]
    base, tri, four = stand.SIZES[method]
    loc = (word & 65535) if base == 16 else (word & 127) | ((word >> 1) & 0x3F80)
    result = [loc]
    start = 1 << base
    if tri:
        result.append(start + (((word & 0xFFFFFF) * MULT) >> (32 - tri)))
        start += 1 << tri
    if four:
        result.append(start + ((word * MULT) >> (32 - four)))
    return result


def check(layout, method, truth):
    # Verify the exact lookup values and integer reconstruction for every
    # text. Model the body of a pack starting on a line and page boundary.
    n, body, take, ends, edge_ptr, inside, ptr = layout
    data, width = tables(method)

    def part(w, ix):
        addr = addresses(method, w)
        values = data[addr[0]].astype("i4") - 64
        for col in addr[1:]:
            assert col.min() >= width
            values += data[col].view("i1")
        return np.add.reduceat(values, ix, dtype="i8"), np.column_stack(addr)

    left, edges = part(ends, edge_ptr)
    total, inner = part(inside, ptr)
    scaled = total * body
    scores = left + np.sign(scaled) * (np.abs(scaled) // take)
    np.testing.assert_array_equal(np.clip((scores + 32) // 64, 1, n), truth)
    slices = [
        np.concatenate((edges[a:b], inner[c:d])).ravel()
        for a, b, c, d in zip(
            edge_ptr,
            np.r_[edge_ptr[1:], len(edges)],
            ptr,
            np.r_[ptr[1:], len(inner)],
            strict=True,
        )
    ]
    sizes = np.array([len(np.unique(row >> 7)) for row in slices])
    row = {
        "method": method,
        "texts": len(n),
        "loads": sum(map(len, slices)),
        "median_lines": float(np.median(sizes)),
        "p95_lines": int(np.quantile(sizes, 0.95, method="higher")),
    }
    for k, selected in (("first16", slices[:16]), ("all", slices)):
        addr = np.concatenate(selected)
        row[k + "_lines"] = len(np.unique(addr >> 7))
        row[k + "_pages"] = len(np.unique(addr >> 14))
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    results = []
    with np.load(LAB / f"standalone/{PROFILE}.npz") as data:
        for g in stand_inputs.LARGE:
            j = stand_inputs.GROUPS.index(g)
            a, b = data["edges"][j : j + 2]
            layout = recount.plan(json.loads(stand_inputs.path(g).read_bytes()))
            assert len(layout[0]) == b - a
            for k in ("segmented", "compact", *stand.SIZES):
                result = check(layout, k, data[k][a:b])
                print(g, result, flush=True)
                results.append(dict(group=g, **result))
    csv_out("lines.csv", results)
