"""Fit an integer update to the pair table using only calibration aggregates."""

import json

import numpy as np
import scipy.sparse as sp
from cache_lab import LAB, TRAIN

OUT = LAB / "center"
PARTS = (
    "fit",
    "formats",
    "sentences6",
    "wiki7",
    "commands10",
    "queries13",
    "technical14",
    "machine16",
)


# Only the eight calibration folders above contribute to fitted scores.
PILOT = (0, 5, 8, 11, 15, 20)
ROBUST = ("ratio", "winsor", "midpoint", "log")
GRID = (
    *(
        (p, c)
        for p in ("all", "body", "natural", "blocks", "articles")
        for c in (0.5, 0.1, 0.02)
    ),
    *((p, c) for p in ("all", "body") for c in (0.005, 0.001, 0.0002)),
    *((p, c) for p in ROBUST for c in (0.02, 0.005, 0.001)),
)


def strata(n):
    from tiny_fit import fit

    rows = []
    for name in PARTS:
        groups = json.loads(
            (fit.DATA_ROOT / f"target/lab/v2/{name}/groups.json").read_bytes()
        )
        rows.extend(
            (name, group) if isinstance(group, str) else tuple(group[:3])
            for group in groups
        )
        print(name, len(groups), len(set(rows)), flush=True)
    assert len(rows) == len(n) == 894014
    bands = np.searchsorted([128, 512], n)
    _, base = np.unique(["/".join(map(str, x)) for x in rows], return_inverse=True)
    codes = (3 * base + bands).astype("i4")
    source = {c: r for r, c in zip(rows, codes, strict=True)}
    labels, g, count = np.unique(codes, return_inverse=True, return_counts=True)
    size = np.bincount(g, weights=n)
    keep = (size >= 4096) & (count >= 16)
    active = np.flatnonzero(keep)
    ids = keep.cumsum(dtype="i4") - 1
    names = [source[labels[j]] for j in active]
    print(
        "active", len(names), "out of", len(keep), int(np.sum(count[keep])), flush=True
    )
    return np.where(keep[g], ids[g], len(names)), labels[active] % 3, names


def aggregate():
    a = np.load(TRAIN / "targets.npz")
    n, y, ptr = a["lengths"], a["y"].astype("i8"), a["ptr"]
    assert ptr[-1] == n.sum() == 95138739
    group, bands, names = strata(n)
    ngroups = len(names)
    ysum = np.array(
        [
            np.bincount(group, weights=2 * col - 1, minlength=ngroups + 1)[:ngroups]
            for col in y.T
        ]
    ).T
    assert ysum.shape == (ngroups, y.shape[1])
    windows = np.load(TRAIN / "windows.npy", mmap_mode="r")
    g = np.repeat(np.tile(group, 2).astype("i4"), np.diff(ptr))
    word = (windows >> 8).astype("u4")
    indices = (word & 65535, (word * np.uint32(0x9E3779B9)) >> 16)
    for table, idx in zip(("pair", "hash"), indices, strict=True):
        blocks = []
        for j in range(0, ngroups, 256):
            mask = (g >= j) & (g < min(j + 256, ngroups))
            key = ((g[mask] - j) << 16) | idx[mask].astype("i4")
            counts = np.bincount(key, minlength=min(ngroups - j, 256) * 65536).reshape(
                -1, 65536
            )
            blocks.append(sp.csr_matrix(counts.astype("i4")))
        mat = sp.vstack(blocks, format="csr")
        print(table, mat.shape, mat.nnz, mat.sum(), flush=True)
        np.testing.assert_array_equal(
            np.asarray(mat.sum(axis=1)).ravel(), np.bincount(group, weights=n)[:ngroups]
        )
        sp.save_npz(OUT / (table + ".npz"), mat)
    np.savez(OUT / "group.npz", n=n, bands=bands, target=ysum * 64)
    (OUT / "parts.json").write_text(json.dumps(names))


def coefficients(ids):
    values = np.column_stack(
        [np.fromfile(LAB / f"scores/long/p16+h16-{i}.bin", dtype="u1") for i in ids]
    ).astype("i4")
    values[:65536] -= 64
    values[65536:] -= 128
    return values


def select(policy, bands, groups):
    ordinary = {
        "prose",
        "writing",
        "technical",
        "language",
        "sentence",
        "wiki",
        "query",
        "utterance",
        "program",
        "classical",
        "brief",
    }
    picked = np.array([k in ordinary for _, k, *_ in groups])
    if policy == "all":
        return bands >= 0
    if policy == "body":
        return bands >= 1
    if policy == "natural":
        return picked
    if policy == "blocks":
        return (bands >= 1) & picked
    if policy == "articles":
        return (bands >= 1) & np.array(
            [
                k in {"wiki", "sentence", "prose", "writing", "language"}
                for _, k, *_ in groups
            ]
        )
    raise KeyError(policy)


def solve(table, words, loss, penalty, min_count=256, cap=8):
    from tiny_fit import fit

    # Minimize the sum of squared errors in group totals divided by bytes,
    # penalizing changes to the prior by the number of affected positions.
    count = np.asarray(table.sum(axis=0), dtype="f8").ravel()
    scale = 1 / np.sqrt(words)
    a = table.multiply(scale[:, None]).tocsr().astype("f4")
    rhs = (loss * scale[:, None]).astype("f4")
    cost = (count + min_count) * penalty
    delta = fit.solve_cg(a, rhs, cost, steps=20)
    rounded = np.rint(delta).clip(-cap, cap)
    # Discrete coordinate descent on the highest impact slots. The other
    # coefficients keep their rounded values. This uses integer units of 1/64.
    tx = a.T.tocsr()
    error = rhs - a @ rounded
    xx = np.asarray(tx.multiply(tx).sum(axis=1)).ravel()
    order = np.argsort(-xx, kind="stable")[:1536]
    for _ in range(3):
        for j in order:
            lo, hi = tx.indptr[j : j + 2]
            ix = tx.indices[lo:hi]
            v = tx.data[lo:hi]
            old = rounded[j]
            step = np.rint((v @ error[ix] - cost[j] * old) / (xx[j] + cost[j]))
            step = (old + step).clip(-cap, cap) - old
            error[ix] -= v[:, None] * step
            rounded[j] += step
    return rounded.astype("i4")


def weighted_median(x, w):
    order = np.argsort(x, kind="stable")
    slot = np.searchsorted(np.cumsum(w[order]), w.sum() / 2)
    return x[order[slot]]


def residuals(y, pred, group, active, ids):
    # Truth for each alignment combined, same 1/64 units as before.
    target = (2 * y[:, ids].astype("i8") - 1) * 64
    result = {
        k: np.zeros((active, len(ids)))
        for k in ("all", "ratio", "winsor", "midpoint", "log")
    }
    edges = np.cumsum([0, *np.bincount(group)])
    order = np.argsort(group, kind="stable")
    for j in range(active):
        ix = order[edges[j] : edges[j + 1]]
        orig = pred[ix]
        t = target[ix]
        diff = (t - orig).astype("f8")
        result["all"][j] = diff.sum(axis=0)
        x = orig.astype("f8").clip(64)
        ref = t.astype("f8").clip(64)
        err = (ref - x) / x
        for a in range(len(ids)):
            r = weighted_median(err[:, a], x[:, a])
            result["ratio"][j, a] = x[:, a].sum() * r
        result["midpoint"][j] = 0.5 * (result["all"][j] + result["ratio"][j])
        bound = np.maximum(128, ref * 0.05)
        result["winsor"][j] = np.clip(diff, -bound, bound).sum(axis=0)
        result["log"][j] = x.sum(axis=0) * np.expm1(
            (x * np.log(ref / x)).sum(axis=0) / x.sum(axis=0)
        )
    return result


def robust_targets(ids, prior, pair_counts, hashed):
    raw = np.load(TRAIN / "targets.npz")
    n, y, ptr = raw["lengths"], raw["y"], raw["ptr"]
    group, _, groups = strata(n)
    g = len(groups)
    windows = np.load(TRAIN / "windows.npy", mmap_mode="r")
    pair = (windows >> 8).astype("u4")
    slot = ((pair * np.uint32(0x9E3779B9)) >> 16) + 65536
    pair &= 65535
    pred = []
    for j in range(len(ids)):
        # Prefixes allow for empty alignments.
        sums = np.empty(len(windows) + 1, "i8")
        sums[0] = 0
        value = prior[:, j]
        np.cumsum(value[pair] + value[slot], out=sums[1:])
        pred.append(np.diff(sums[ptr]).reshape(2, -1).sum(axis=0))
        print("ready", ids[j], flush=True)
        del sums
    del pair, slot
    results = residuals(y, np.stack(pred, axis=1), group, g, ids)
    act = pair_counts @ prior[:65536].astype("i8") + hashed @ prior[65536:].astype("i8")
    ref = np.load(OUT / "group.npz")["target"][:, ids]
    np.testing.assert_array_equal(ref - act, results["all"])
    for k, v in results.items():
        print("available", k, np.round(v.sum(0) * 100 / ref.sum(0), 3), flush=True)
    return results


def fit_aggregates(ids, choices):
    a = np.load(OUT / "group.npz")
    names = json.loads((OUT / "parts.json").read_bytes())
    prior = coefficients(ids)
    x = sp.load_npz(OUT / "pair.npz")
    h = sp.load_npz(OUT / "hash.npz")
    bytes_ = np.asarray(x.sum(axis=1)).ravel()
    y = a["target"][:, ids]
    err = y - (x @ prior[:65536].astype("i8") + h @ prior[65536:].astype("i8"))
    robust = (
        robust_targets(ids, prior, x, h) if any(p in ROBUST for p, _ in choices) else {}
    )
    for policy, penalty in choices:
        use = select("all" if policy in ROBUST else policy, a["bands"], names)
        loss = robust.get(policy, err)
        print(
            policy,
            penalty,
            "groups",
            int(use.sum()),
            "bytes",
            int(bytes_[use].sum()),
            flush=True,
        )
        key = f"{policy}-{penalty:g}"
        delta = solve(x[use], bytes_[use], loss[use], penalty)
        values = (prior[:65536] + delta).clip(-64, 191)
        post = err - x @ (values - prior[:65536]).astype("i8")
        for j, i in enumerate(ids):
            base = (values[:, j] + 64).astype("u1").tobytes()
            corr = prior[65536:, j].astype("i1").tobytes()
            (OUT / f"{key}-{i}.bin").write_bytes(base + corr)
        print(
            "changed",
            np.count_nonzero(values - prior[:65536], axis=0),
            "after",
            np.round(-post[use].sum(0) * 100 / y[use].sum(0), 3),
            flush=True,
        )
