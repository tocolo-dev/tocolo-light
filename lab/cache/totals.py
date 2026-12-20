"""Learn segment counts from totals for the calibration profile without spans."""

import argparse

import numpy as np
import scipy.sparse as sp
from book_fit import candidates, vocab
from build import put
from cache_lab import LAB, TRAIN

# isort: split
import v3_fit as fit

TOTALS = LAB / "totals"
I = 13


def scores(coef, begin, lens, n, ptr):
    # Convert the two fitted disjoint alignments to one score at each byte.
    wide = np.load(TRAIN / "windows.npy", mmap_mode="r")
    pair = ((wide >> 8) & 65535).astype("i4")
    code = (((wide & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)) >> 44).astype("i4")
    points = coef[pair].astype("i4") + coef[65536 + code] - 192
    start = n.cumsum(dtype="i4") - n
    buf = np.empty(len(wide), dtype="i4")
    for j in (0, 1):
        left, right = j * len(n), (j + 1) * len(n)
        sub = ptr[left : right + 1]
        offsets = (start + j - 2 * sub[:-1]).repeat(np.diff(sub))
        loc = offsets + 2 * np.arange(sub[0], sub[-1], dtype="i4")
        buf[loc] = points[sub[0] : sub[-1]]
    raw = np.add.reduceat(buf, begin)
    raw[lens.cumsum() - 1] += 64
    return raw.astype("f4") / 128


def learn(folder):
    texts, y, weights, n, spans = fit.load_calibration()
    assert fit.PROFILES[I][0] == "mistral-legacy"
    assert not spans(I)[1].any()
    begin, keep, h, index, count, lens = vocab(texts)
    del texts
    y = y[:, I]
    ptr = np.load(TRAIN / "targets.npz")["ptr"]
    coef = np.fromfile(LAB / "scores" / folder / f"p16+d20-{I}.bin", "u1")
    raw = scores(coef, begin, lens, n, ptr)
    starts = np.r_[0, lens.cumsum()]
    residual = y - np.add.reduceat(raw, starts[:-1])
    prior = (np.bincount(index, raw[keep]) / count).astype("f4")
    # A common segment is a candidate for a fixed count. Keep sparse or
    # inconsistent entries on the contextual fallback.
    active = count >= 2
    use = active[index]
    ix = np.zeros(len(keep), "i4")
    ix[keep] = (np.cumsum(active, dtype="i4") - 1)[index]
    valid = keep.copy()
    valid[keep] = use
    ix[~valid] = 0
    base = raw.copy()
    base[keep] = np.where(use, prior[index], raw[keep])
    x = sp.csr_matrix(
        (valid.astype("f4"), ix, starts.copy()), shape=(len(y), int(active.sum()))
    )
    x.eliminate_zeros()
    x.sum_duplicates()
    x.data *= weights.repeat(np.diff(x.indptr))
    loss = (y - np.add.reduceat(base, starts[:-1])) * weights
    delta = fit.solve_cg(x, loss[:, None], np.full(x.shape[1], 0.08, "f4"), steps=25)
    prior[active] += delta[:, 0]
    print(
        "segments",
        len(h),
        "active",
        active.sum(),
        "mean abs residual before",
        np.mean(abs(residual)),
        flush=True,
    )
    TOTALS.mkdir(exist_ok=True)
    np.savez(TOTALS / (folder + ".npz"), h=h, prior=prior, count=count)


def export(folder, bits=19, lanes=4, threshold=0.20, support=3):
    with np.load(TOTALS / (folder + ".npz")) as data:
        h, prior, count = (data[k] for k in ("h", "prior", "count"))
    chosen, slots = candidates(h, count, bits, lanes)
    k = np.rint(prior)
    use = (abs(k - prior) <= threshold) & (k >= 1) & (k <= 15) & (count >= support)
    use = use[chosen]
    book = np.zeros(1 << bits, "<u2")
    hit = chosen[use]
    book[slots[use]] = (k[hit].astype("u2") << 12) | ((h[hit] >> 20) & 4095).astype(
        "u2"
    )
    return book


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Use checks")
    learn(args.folder)
    for b in (18, 19, 20):
        for threshold in (0.08, 0.15, 0.20, 0.30, 0.40, 0.50):
            for support in (2, 5):
                book = export(args.folder, b, 4, threshold, support)
                put(
                    TOTALS / f"{args.folder}-{b}-{int(threshold * 100)}-{support}.bin",
                    book.tobytes(),
                )
