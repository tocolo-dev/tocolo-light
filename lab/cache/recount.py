"""Independent integer replay of the three long scorers. No Rust or fit imports."""

import numpy as np


def phase(k):
    mask = (1 << 32) - 1
    a = (k * 0x9E3779B9) & mask
    b = ((a ^ (a >> 16)) * 0x7FEB352D) & mask
    return (((b ^ (b >> 15)) * 0x846CA68B) & mask) >> 16


def plan(texts, *, limit=4096, block=32):
    assert block >= 2 and not block & (block - 1)
    assert block <= limit and not limit & (limit - 1)
    assert 4 * limit // block <= 512
    pos = []
    for t in texts:
        s = t.encode()
        # The byte scorers apply to ordinary spans. The constant-run overrides
        # and short word dictionary have independent tests.
        if len(s) > 128 and len(set(s)) > 10:
            pos.append(s)
    n = np.array([len(s) for s in pos], dtype=np.int64)
    assert len(pos) > 0
    body = (n - 6) // 2
    cap = limit * np.where(n < 32768, 1, np.where(n < 131072, 2, 4))
    take = np.minimum(body, cap // 2)
    left = []
    centers = []
    last = []
    phases = np.array([phase(i + 1) for i in range(512)])
    for s, total, num in zip(pos, body, take, strict=True):
        buf = b"\xff\xff" + s + b"\xff" * 7
        windows = np.ndarray((len(s),), "<u8", buf, strides=(1,))
        left.append(windows[0])
        if total == num:
            section = windows[2 : 2 + 2 * total : 2]
        else:
            count = int(num * 2 // block)
            bins = np.arange(count) * 65536 + phases[:count]
            skip = (total - num) * bins // (count * 65536)
            starts = 2 + np.arange(count) * block + 2 * skip
            section = windows[starts[:, None] + np.arange(0, block, 2)].ravel()
        assert len(section) == num
        centers.append(section)
        last.append(windows[2 + 2 * total :: 2])
    # First and last windows stay exact in location even when sampled.
    ends = np.concatenate([np.r_[a, b] for a, b in zip(left, last, strict=True)])
    edge_ptr = np.cumsum([0, *[1 + len(b) for b in last]], dtype=np.int64)[:-1]
    ptr = np.cumsum(np.r_[np.int64(0), take])[:-1]
    return n, body, take, ends, edge_ptr, np.concatenate(centers), ptr


def evaluate(layout, pack, pair, quartet):
    n, body, take, ends, edge_ptr, w, ptr = layout
    raw = np.frombuffer(pack, dtype="u1", offset=8)
    p = np.frombuffer(pair, dtype="u1")
    q = np.frombuffer(quartet, dtype="u1")

    def score(x, table):
        window = (x >> 8).astype("u4")
        base = table[window & 65535].astype("i4") - 64
        if table is raw:
            key = ((x & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)) >> 44
        else:
            key = (window * np.uint32(0x9E3779B9)) >> 16
        return base + table[65536:].view("i1")[key]

    def finish(edges, num):
        numerator = num * body
        scaled = np.sign(numerator) * (abs(numerator) // take)
        return np.clip((edges + scaled + 32) // 64, 1, n)

    edge = np.add.reduceat(score(ends, raw), edge_ptr, dtype=np.int64)
    interior = score(w, raw)
    base = finish(edge, np.add.reduceat(interior, ptr, dtype=np.int64))
    other = finish(
        np.add.reduceat(score(ends, p), edge_ptr, dtype=np.int64),
        np.add.reduceat(score(w, p), ptr, dtype=np.int64),
    )
    pairs = take // 2
    start = pairs.cumsum() - pairs
    ix = np.repeat(ptr - 2 * start, pairs) + 2 * np.arange(pairs.sum())
    x = w[ix]
    j = ((x >> 16).astype("u4") * np.uint32(0x9E3779B9)) >> 16
    scores = (
        q[(x >> 8) & 65535].astype("i4")
        + q[(x >> 24) & 65535]
        - 128
        + q[65536:].view("i1")[j]
    )
    inside = np.add.reduceat(scores, start, dtype=np.int64)
    inside += (take % 2) * interior[ptr + take - 1]
    return {
        "compact": base,
        "pair": np.where(n <= 512, base, other),
        "quartet": np.where(n <= 512, base, finish(edge, inside)),
    }


def verify(texts, blocks, packs):
    mask = np.array(
        [len(t.encode()) > 128 and len(set(t.encode())) > 10 for t in texts]
    )
    geometry = plan(texts)
    assert len(geometry[0]) == mask.sum()
    for i, block in blocks.items():
        outputs = evaluate(geometry, *packs(i))
        for k, v in outputs.items():
            np.testing.assert_array_equal(block[k][mask], v, err_msg=f"{i} {k}")
    print(
        "independent replay",
        int(mask.sum()),
        "texts",
        int(np.sum(geometry[1] != geometry[2])),
        "sampled",
        flush=True,
    )
