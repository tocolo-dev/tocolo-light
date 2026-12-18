"""Fit and export the unified all-26 v3 tables (V3-PTF128+S4M) strictly from
the official 894,014-text calibration splits (zero validation/evaluation data used).

Architecture (12.38 MiB raw RAM for ALL 26 families, including proxy profiles):
  - Shared cross-family RMS tags: tri_tags (128 KiB), four_tags (128 KiB)
  - Shared Hybrid Rank-3 Six: 1,048,576 x u32 [tag:u8, u1:i8, u2:i8, u3:i8] (4.00 MiB)
    where u1 is CG-refined universal 6-gram delta and (u2, u3) are top-2 centered
    orthogonal cross-family SVD components across all 18 exact-span tokenizers.
  - Per-family full-rank tables (320 KiB/fam x 26 = 8.13 MiB):
    Pair (64 KiB u8, bias +64), Tri (128 KiB i8), Four (128 KiB i8), plus 3 x i16
    fixed-point multipliers for the shared Six basis (1/4096 token per i8 unit).

On-disk files written to src/v3/ (expanded once at compile time by build.rs):
  - src/v3/shared.bin   (de-interleaved tags + basis planes)
  - src/v3/families.bin (lossless MST parent-delta encoded per-family tables)
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("TOCOLO_LIGHT_DATA", ROOT))
if not (DATA_ROOT / "target/lab/v2/fit/texts.jsonl").is_file():
    # Allow running inside a git worktree whose sibling checkout owns target/lab.
    common = ROOT / ".git"
    if common.is_file():
        gitdir = Path(common.read_text().split(":", 1)[1].strip())
        candidate = gitdir.parents[2]
        if (candidate / "target/lab/v2/fit/texts.jsonl").is_file():
            DATA_ROOT = candidate

sys.path.insert(0, str(ROOT / "lab"))
from profiles import PROFILES  # noqa: E402

EXACT = tuple(i for i, (_, _, lvl) in enumerate(PROFILES) if lvl == "exact")
N_FAMS = len(PROFILES)
S3 = 1 << 17  # 131,072 Tri slots (128 KiB tags + 128 KiB/fam)
S4 = 1 << 17  # 131,072 Four slots (128 KiB tags + 128 KiB/fam)
S6 = 1 << 20  # 1,048,576 Six slots (4.00 MiB shared u32 Rank-3)
PAIR_COUNT = 1 << 16
MAGIC = b"TLV3"


def _group(b: int) -> int:
    if b == 255: return 0
    if b == 32: return 1
    if 97 <= b <= 122: return 2
    if 65 <= b <= 90: return 3
    if 48 <= b <= 57: return 4
    if b in (10, 13): return 5
    if b == 9: return 6
    if b in b",;:.": return 7
    if b in b"()[]{}": return 8
    if b in (34, 39): return 9
    if b == 95: return 10
    if b < 32 or b == 127: return 16
    if b < 128: return 11
    if b < 192: return 12
    if b < 224: return 13
    if b < 240: return 14
    return 15


CLS = np.array([_group(b) for b in range(256)], dtype=np.int32)
CLASS_COUNT = 17
COARSE = (CLS[:, None] * CLASS_COUNT + CLS[None, :]).ravel()
GROUPS = CLASS_COUNT * CLASS_COUNT


def h64_u32(w: np.ndarray) -> np.ndarray:
    return w.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)


def hash64(w: np.ndarray) -> np.ndarray:
    return w * np.uint64(0x9E3779B97F4A7C15)


def _v2_weights(y: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    w = 1.0 / np.sqrt(3.0 + y.mean(axis=1))
    for factor, groups in [
        (0.35, "short random runs whitespace transition mono numeric rare nonword period"),
        (1.5, "writing prose technical brief language"),
        (0.75, "mix"),
        (0.6, "gibberish symbol values repeat edges control icon"),
        (1.15, "wiki"),
        (1.4, "sentence"),
        (1.2, "classical program"),
        (0.25, "start inner capstart cap"),
    ]:
        w[np.isin(kinds, groups.split())] *= factor
    return w.astype(np.float32)


def _verify_mask(mask: np.ndarray, lengths: np.ndarray, y: np.ndarray) -> np.ndarray:
    assert len(mask) == lengths.sum() and mask.max() <= 2
    offsets = lengths.cumsum() - lengths
    covered = mask[offsets] == 1
    sums = np.add.reduceat(mask, offsets)
    assert np.array_equal(sums[covered], y[covered])
    return covered


def load_calibration():
    """Load the 8 official calibration splits (894,014 texts), weights, and span loader."""
    v2_dir = DATA_ROOT / "target/lab/v2"
    bdir = DATA_ROOT / "target/lab/boundary"
    texts, ys, ws, split_ranges = [], [], [], []

    for folder, scale in [("fit", 1.0), ("formats", 0.45)]:
        d = v2_dir / folder
        with (d / "texts.jsonl").open() as f:
            t = [json.loads(line).encode("utf-8") for line in f]
        y = np.loadtxt(d / "labels.tsv", dtype=np.float32)
        kinds = np.array(json.loads((d / "groups.json").read_bytes()), dtype=object)
        w = (_v2_weights(y, kinds) ** 0.9) * scale
        start = len(texts)
        texts.extend(t)
        ys.append(y)
        ws.append(w)
        split_ranges.append((folder, start, len(texts)))

    for folder in ("sentences6", "wiki7", "commands10", "queries13", "technical14", "machine16"):
        d = v2_dir / folder
        with (d / "texts.jsonl").open() as f:
            t = [json.loads(line).encode("utf-8") for line in f]
        y = np.loadtxt(d / "labels.tsv", dtype=np.float32)
        groups = json.loads((d / "groups.json").read_bytes())
        kinds = np.asarray([row[1] for row in groups], dtype=object)
        w = _v2_weights(y, kinds) ** 0.9
        start = len(texts)
        texts.extend(t)
        ys.append(y)
        ws.append(w)
        split_ranges.append((folder, start, len(texts)))

    truth = np.vstack(ys)
    weights = np.concatenate(ws).astype(np.float32)
    assert len(texts) == 894014, f"Expected 894014 calibration texts, got {len(texts)}"
    lengths = np.array(list(map(len, texts)), dtype=np.int32)

    span_slices = [
        ("profiles", 0, split_ranges[1][2]),
        ("language", split_ranges[2][1], split_ranges[2][2]),
        ("world", split_ranges[3][1], split_ranges[3][2]),
        ("commands", split_ranges[4][1], split_ranges[4][2]),
        ("queries", split_ranges[5][1], split_ranges[5][2]),
        ("technical", split_ranges[6][1], split_ranges[6][2]),
        ("machine", split_ranges[7][1], split_ranges[7][2]),
    ]

    def load_spans(profile_idx: int):
        family = PROFILES[profile_idx][0]
        if PROFILES[profile_idx][2] != "exact":
            return None, np.zeros(len(texts), dtype=bool)
        parts, valids = [], []
        for sdir, lo, hi in span_slices:
            raw = np.fromfile(bdir / sdir / f"{family}.starts", dtype=np.uint8)
            valid = _verify_mask(raw, lengths[lo:hi], truth[lo:hi, profile_idx])
            parts.append(raw)
            valids.append(valid)
        mask = np.concatenate(parts + [np.zeros(1, dtype=np.uint8)]).astype(np.float32)
        return mask, np.concatenate(valids)

    return texts, truth, weights, lengths, load_spans


def build_windows_dual(texts):
    n = np.array([len(t) for t in texts], dtype=np.int32)
    c_even = (n + 1) // 2
    c_odd = n // 2
    ptr_e = np.zeros(len(texts) + 1, dtype=np.int32)
    c_even.cumsum(out=ptr_e[1:])
    ptr_o = np.zeros(len(texts) + 1, dtype=np.int32)
    c_odd.cumsum(out=ptr_o[1:])
    ptr = np.concatenate([ptr_e, ptr_o[1:] + ptr_e[-1]])

    sep = b"\xff" * 5
    buf = sep + sep.join(texts) + sep + b"\xff"
    wide = np.ndarray((len(buf) - 7,), "<u8", buf, strides=(1,))
    begin = (n + 5).cumsum(dtype=np.int32) - n - 2
    out = np.empty(ptr[-1], dtype=np.uint64)
    ie = (begin - 2 * ptr_e[:-1]).repeat(c_even) + 2 * np.arange(ptr_e[-1], dtype=np.int32)
    out[: ptr_e[-1]] = wide[ie] & np.uint64((1 << 48) - 1)
    io = (begin + 1 - 2 * ptr_o[:-1]).repeat(c_odd) + 2 * np.arange(ptr_o[-1], dtype=np.int32)
    out[ptr_e[-1] :] = wide[io] & np.uint64((1 << 48) - 1)
    return out, n, ptr


def aligned_labels(starts, n, ptr):
    m = len(n)
    even = ptr[: m + 1]
    odd = ptr[m:] - even[-1]

    def _centered(st, lengths, p):
        loc = lengths.cumsum(dtype=np.int32) - lengths - 2 * p[:-1]
        loc = loc.repeat(np.diff(p)) + 2 * np.arange(p[-1], dtype=np.int32)
        first, second = st[loc], st[loc + 1]
        second[p[1:][lengths % 2 == 1] - 1] = 0
        return second, first

    keep = np.ones(len(starts), dtype=bool)
    keep[n.cumsum() - n] = False
    a0, a1 = _centered(starts, n, even)
    b0, b1 = _centered(starts[keep], np.maximum(n - 1, 0), odd)
    return np.concatenate([a0, b0]), np.concatenate([a1, b1])


def oof_presence_mask(w_u64, ptr, n_texts, folds=4):
    """Keep only n-grams occurring in >= 2 distinct text folds."""
    row_fold = np.arange(n_texts, dtype=np.uint8) % folds
    win_fold = np.repeat(np.tile(row_fold, 2), np.diff(ptr))
    u_w, inv = np.unique(w_u64, return_inverse=True)
    fmask = np.zeros(len(u_w), dtype=np.uint8)
    np.bitwise_or.at(fmask, inv, np.uint8(1) << win_fold)
    multi = (fmask & (fmask - np.uint8(1))) != 0
    return multi[inv]


def sparse_from_ids(ids, ncols, ptr, active=None):
    v = np.ones(len(ids), dtype=np.float32) if active is None else active.astype(np.float32)
    x = sp.csr_matrix((v, ids.copy(), ptr.copy()), shape=(len(ptr) - 1, ncols))
    x.eliminate_zeros()
    x.sum_duplicates()
    return x


def solve_cg(x, b, penalty, steps=56, tx=None, col_sq=None):
    """Jacobi-preconditioned multi-RHS damped conjugate gradients:
    solves (X^T X + diag(penalty)) u = X^T b."""
    if tx is None:
        tx = x.T.tocsr()
    if col_sq is None:
        col_sq = np.asarray(tx.multiply(tx).sum(axis=1)).ravel()
    inv = (1.0 / (col_sq.astype(np.float64) + penalty.astype(np.float64)))[:, None]
    pen = penalty.astype(np.float64)[:, None]
    rhs = (tx @ b).astype(np.float64)
    u = np.zeros_like(rhs)
    r = rhs.copy()
    d = r * inv
    norm = (d * r).sum(axis=0)
    norm0 = np.maximum(norm.copy(), 1e-30)
    for _ in range(steps):
        if np.all(norm / norm0 < 1e-12):
            break
        ap = (tx @ (x @ d.astype(np.float32))).astype(np.float64) + pen * d
        alpha = norm / np.maximum((d * ap).sum(axis=0), 1e-30)
        u += d * alpha[None, :]
        r -= ap * alpha[None, :]
        z = r * inv
        new = (r * z).sum(axis=0)
        d = z + d * (new / np.maximum(norm, 1e-30))[None, :]
        norm = new
    return u.astype(np.float32)


class UniqueIndex64:
    def __init__(self, w_u64, slots, mask_allow=None):
        self.slots = slots
        self.shift = 64 - slots.bit_length() + 1
        is64 = int(w_u64.max()) > 0xFFFFFFFF
        hv = hash64(w_u64) if is64 else h64_u32(w_u64.astype(np.uint32))
        self.keys = (hv >> np.uint64(self.shift)).astype(np.int32)
        self.tags_all = (hv >> np.uint64(self.shift - 8)).astype(np.uint8)
        self.mask_allow = mask_allow
        if mask_allow is not None:
            self.active_idx = np.flatnonzero(mask_allow)
            u_w, self.inv_a, self.freq = np.unique(w_u64[mask_allow], return_inverse=True, return_counts=True)
        else:
            self.active_idx = None
            u_w, self.inv_a, self.freq = np.unique(w_u64, return_inverse=True, return_counts=True)
        self.inv_a = self.inv_a.astype(np.int32)
        u_hv = hash64(u_w) if is64 else h64_u32(u_w.astype(np.uint32))
        self.u_k = (u_hv >> np.uint64(self.shift)).astype(np.int32)
        self.u_t = (u_hv >> np.uint64(self.shift - 8)).astype(np.uint8)
        self.n_u = len(u_w)
        self.denom = (self.freq + 3.0).astype(np.float32)

    def select_shared_rms(self, r_iter, n_fams, min_freq=2):
        m_mat = np.empty((self.n_u, n_fams), dtype=np.float32)
        for fi, r in enumerate(r_iter):
            rv = r[self.active_idx] if self.active_idx is not None else r
            m_mat[:, fi] = np.bincount(self.inv_a, rv, minlength=self.n_u).astype(np.float32) / self.denom
        rms = np.sqrt((m_mat * m_mat).mean(axis=1))
        mean_all = m_mat.mean(axis=1)
        del m_mat
        impact = self.freq.astype(np.float32) * rms
        impact[self.freq < min_freq] = 0.0
        order = np.argsort(impact, kind="mergesort")
        nz = impact[order] > 0.0
        order = order[nz]
        ok = self.u_k[order]
        tags = np.zeros(self.slots, dtype=np.uint8)
        win_u = np.full(self.slots, -1, dtype=np.int32)
        win_u[ok] = order
        valid = win_u >= 0
        chosen_u = win_u[valid]
        tags[valid] = self.u_t[chosen_u]
        mean_init = np.zeros(self.slots, dtype=np.float32)
        mean_init[valid] = mean_all[chosen_u]
        keep = (self.tags_all == tags[self.keys]) & valid[self.keys]
        if self.mask_allow is not None:
            keep &= self.mask_allow
        return tags, mean_init, keep

    def select_hybrid_r3(self, r_iter, n_fams, min_freq=2):
        m_mat = np.empty((self.n_u, n_fams), dtype=np.float32)
        for fi, r in enumerate(r_iter):
            rv = r[self.active_idx] if self.active_idx is not None else r
            m_mat[:, fi] = np.bincount(self.inv_a, rv, minlength=self.n_u).astype(np.float32) / self.denom
        rms = np.sqrt((m_mat * m_mat).mean(axis=1))
        impact = self.freq.astype(np.float32) * rms
        impact[self.freq < min_freq] = 0.0
        order = np.argsort(impact, kind="mergesort")
        nz = impact[order] > 0.0
        order = order[nz]
        ok = self.u_k[order]
        tags = np.zeros(self.slots, dtype=np.uint8)
        win_u = np.full(self.slots, -1, dtype=np.int32)
        win_u[ok] = order
        valid = win_u >= 0
        chosen_u = win_u[valid]
        tags[valid] = self.u_t[chosen_u]

        m_sub = m_mat[chosen_u].astype(np.float64)
        del m_mat
        m_mean = m_sub.mean(axis=1, keepdims=True)
        m_cent = m_sub - m_mean
        fw = self.freq[chosen_u].astype(np.float64)
        gram = (m_cent * fw[:, None]).T @ m_cent
        eigvals, eigvecs = np.linalg.eigh(gram)
        idx_desc = np.argsort(eigvals)[::-1]
        v2 = eigvecs[:, idx_desc[:2]]
        u2 = (m_cent @ v2).astype(np.float32)

        u2_q = np.zeros((self.slots, 2), dtype=np.int8)
        sc2 = np.ones(2, dtype=np.float32)
        for c in range(2):
            p = float(np.percentile(np.abs(u2[:, c]), 99.95))
            sc = max(p / 127.0, 1e-6)
            sc2[c] = sc
            u2_q[valid, c] = np.clip(np.rint(u2[:, c] / sc), -127, 127).astype(np.int8)

        keep = (self.tags_all == tags[self.keys]) & valid[self.keys]
        if self.mask_allow is not None:
            keep &= self.mask_allow
        mean_init = np.zeros(self.slots, dtype=np.float32)
        mean_init[valid] = m_mean[:, 0].astype(np.float32)
        return tags, mean_init, u2_q, sc2, keep


def build_mst(rows_u8: np.ndarray):
    n = len(rows_u8)
    r_i16 = rows_u8.astype(np.int16)
    mean_row = np.rint(r_i16.mean(axis=0)).astype(np.int16)
    root = int(np.argmin(np.abs(r_i16 - mean_row[None, :]).sum(axis=1)))
    dist = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            d = int(np.abs(r_i16[i] - r_i16[j]).sum())
            dist[i, j] = dist[j, i] = d
    in_tree = {root}
    parent = [255] * n
    order = [root]
    while len(in_tree) < n:
        best = None
        for u in in_tree:
            for v in range(n):
                if v not in in_tree:
                    d = dist[u, v]
                    if best is None or d < best[0]:
                        best = (d, u, v)
        _, u, v = best
        parent[v] = u
        in_tree.add(v)
        order.append(v)
    return order, parent


def encode_mst_delta(rows_u8: np.ndarray, order, parent) -> bytes:
    out = bytearray()
    for fam in order:
        par = parent[fam]
        if par == 255:
            out.extend(rows_u8[fam].tobytes())
        else:
            delta = ((rows_u8[fam].astype(np.int16) - rows_u8[par].astype(np.int16)) & 255).astype(np.uint8)
            out.extend(delta.tobytes())
    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "src/v3")
    parser.add_argument("--check", action="store_true", help="Verify bit-for-bit match against existing src/v3 files")
    args = parser.parse_args()

    t0 = time.monotonic()
    texts, truth, weights, lengths, load_spans = load_calibration()
    print(f"Loaded {len(texts):,} calibration texts ({int(lengths.sum()):,} bytes) in {time.monotonic()-t0:.1f}s")

    w6, n, ptr = build_windows_dual(texts)
    w4 = (w6 >> 8).astype(np.uint32)
    w3 = (w4 & 0xFFFFFF).astype(np.uint32)
    w_vec = np.tile(weights, 2) * np.float32(2**-0.5)
    n_texts = len(texts)
    n_rows = len(ptr) - 1
    zero_mask = np.diff(ptr) == 0

    oof3 = oof_presence_mask(w3.astype(np.uint64), ptr, n_texts)
    oof4 = oof_presence_mask(w4.astype(np.uint64), ptr, n_texts)
    oof6 = oof_presence_mask(w6, ptr, n_texts)

    p_left = (w4 & 0xFFFF).astype(np.int32)
    p_right = ((w4 >> 8) & 0xFFFF).astype(np.int32)
    x_base2 = sp.hstack([
        sparse_from_ids(COARSE[p_right], GROUPS, ptr) + sparse_from_ids(COARSE[p_left], GROUPS, ptr),
        sparse_from_ids(p_right, PAIR_COUNT, ptr) + sparse_from_ids(p_left, PAIR_COUNT, ptr),
    ], format="csr")
    freq_p = np.bincount(p_right, minlength=PAIR_COUNT) + np.bincount(p_left, minlength=PAIR_COUNT)
    grp_den = np.bincount(COARSE, freq_p) + 1.0
    off = GROUPS + PAIR_COUNT

    u_w3, inv_w3, cnt_w3 = np.unique(w3, return_inverse=True, return_counts=True)
    inv_w3 = inv_w3.astype(np.int32)
    denom_w3 = (cnt_w3 + 3.0).astype(np.float32)

    span_fams = []
    yr_sum = np.zeros(len(w6), dtype=np.float32)
    yl_sum = np.zeros(len(w6), dtype=np.float32)
    for fi in EXACT:
        m, valid = load_spans(fi)
        if m is None or not valid.any():
            continue
        span_fams.append(fi)
        yr, yl = aligned_labels(m, n, ptr)
        yr_sum += yr; yl_sum += yl
        del m, yr, yl
    span_set = set(span_fams)
    yr_u = yr_sum / len(span_fams); yl_u = yl_sum / len(span_fams)
    del yr_sum, yl_sum
    ob_u = np.bincount(p_right, yr_u, minlength=PAIR_COUNT) + np.bincount(p_left, yl_u, minlength=PAIR_COUNT)
    gr_u = (np.bincount(COARSE, ob_u) + 0.25) / grp_den
    co_u = (ob_u + gr_u[COARSE]) / (freq_p + 1.0)
    pair_init_u = np.concatenate([gr_u, co_u - gr_u[COARSE]]).astype(np.float32)
    del yr_u, yl_u

    def load_fam_r0_r1(fi):
        m, _ = load_spans(fi)
        yr, yl = aligned_labels(m, n, ptr)
        ob = np.bincount(p_right, yr, minlength=PAIR_COUNT) + np.bincount(p_left, yl, minlength=PAIR_COUNT)
        gr = (np.bincount(COARSE, ob) + 0.25) / grp_den
        co = (ob + gr[COARSE]) / (freq_p + 1.0)
        p_init = np.concatenate([gr, co - gr[COARSE]]).astype(np.float32)
        r0 = (yr + yl - co[p_right] - co[p_left]).astype(np.float32)
        ta = (np.bincount(inv_w3, r0, minlength=len(u_w3)).astype(np.float32)) / denom_w3
        r1 = (r0 - ta[inv_w3]).astype(np.float32)
        return p_init, r0, r1

    # 1. Build shared RMS tags for Tri (128K) & Four (128K)
    idx3 = UniqueIndex64(w3.astype(np.uint64), S3, oof3)
    idx4 = UniqueIndex64(w4.astype(np.uint64), S4, oof4)
    idx6 = UniqueIndex64(w6, S6, oof6)
    print(f"Built unique OOF indices in {time.monotonic()-t0:.1f}s")

    t3, m3_u, kp3 = idx3.select_shared_rms((load_fam_r0_r1(fi)[1] for fi in span_fams), len(span_fams), min_freq=2)
    t4, m4_u, kp4 = idx4.select_shared_rms((load_fam_r0_r1(fi)[2] for fi in span_fams), len(span_fams), min_freq=2)
    print(f"Selected shared RMS Tri/Four tags in {time.monotonic()-t0:.1f}s")

    # 2. Fit universal Stage-1 on y19_mean
    x_raw = sp.hstack([
        x_base2,
        sparse_from_ids(idx3.keys, S3, ptr, kp3),
        sparse_from_ids(idx4.keys, S4, ptr, kp4),
    ], format="csr")
    x_w = x_raw.copy()
    x_w.data *= w_vec.repeat(np.diff(x_w.indptr))
    tx_w = x_w.T.tocsr()
    col_sq_w = np.asarray(tx_w.multiply(tx_w).sum(axis=1)).ravel()

    y19_mean = truth[:, list(EXACT)].mean(axis=1, keepdims=True).astype(np.float32)
    y_univ_dual = np.vstack([y19_mean, y19_mean - 1.0])
    iu = np.concatenate([pair_init_u, m3_u, m4_u]).astype(np.float32)
    pu = np.repeat(np.array([0.3, 0.9, 1.2, 1.5], np.float32), [GROUPS, PAIR_COUNT, S3, S4])
    ry_u = (y_univ_dual - x_raw @ iu[:, None]) * w_vec[:, None]
    cu = iu + solve_cg(x_w, ry_u, pu, steps=56, tx=tx_w, col_sq=col_sq_w).ravel()
    pf_u = cu[COARSE] + cu[GROUPS:off]
    pq_u = (np.clip(np.rint(pf_u * 64.0) + 64.0, 0, 255).astype(np.uint8).astype(np.float32) - 64.0) / 64.0
    t_univ_prior = cu[off : off + S3].astype(np.float32)
    f_univ_prior = cu[off + S3 :].astype(np.float32)
    tq_u = np.clip(np.rint(t_univ_prior * 64.0), -128, 127).astype(np.int8).astype(np.float32) / 64.0
    fq_u = np.clip(np.rint(f_univ_prior * 64.0), -128, 127).astype(np.int8).astype(np.float32) / 64.0
    fx_u = pq_u[p_left] + pq_u[p_right] + np.where(kp3, tq_u[idx3.keys], np.float32(0.0)) + np.where(kp4, fq_u[idx4.keys], np.float32(0.0))
    su = np.add.reduceat(np.append(fx_u, np.float32(0.0)), ptr[:-1]); su[zero_mask] = 0.0
    r_u_tot = y_univ_dual[:, 0] - su
    del fx_u, su

    # 3. Build Shared Hybrid Rank-3 Six (1,048,576 slots x u32 = 4.00 MiB)
    k4 = idx4.keys
    denom4 = np.bincount(k4[kp4], minlength=S4).astype(np.float32) + 4.0

    def iter_r2():
        for fi in span_fams:
            _, _, r1 = load_fam_r0_r1(fi)
            f_mean = np.bincount(k4[kp4], r1[kp4], minlength=S4).astype(np.float32) / denom4
            yield (r1 - np.where(kp4, f_mean[k4], np.float32(0.0))).astype(np.float32)

    t6, m6, u6_23_q, sc6_23, kp6 = idx6.select_hybrid_r3(iter_r2(), len(span_fams), min_freq=2)
    x6u = sparse_from_ids(idx6.keys, S6, ptr, kp6)
    ry6 = (r_u_tot[:, None] - x6u @ m6[:, None]) * w_vec[:, None]
    x6u.data *= w_vec.repeat(np.diff(x6u.indptr))
    u6_1_i8 = np.clip(np.rint((m6 + solve_cg(x6u, ry6, np.full(S6, 1.8, np.float32), steps=56).ravel()) * 64.0), -128, 127).astype(np.int8)
    del x6u, ry6

    b6_f = np.column_stack([
        u6_1_i8.astype(np.float32) / 64.0,
        u6_23_q.astype(np.float32) * sc6_23[None, :],
    ])
    cols_6 = np.empty((n_rows, 3), dtype=np.float32)
    for c in range(3):
        v = np.where(kp6, b6_f[idx6.keys, c], np.float32(0.0))
        s = np.add.reduceat(np.append(v, np.float32(0.0)), ptr[:-1]); s[zero_mask] = 0.0
        cols_6[:, c] = s
    del b6_f, kp6, idx6
    print(f"Fitted Shared Hybrid Rank-3 Six ({S6:,} slots) in {time.monotonic()-t0:.1f}s")

    # 4. Fit ALL 26 FAMILIES in multi-RHS batches
    pair_all = np.empty((N_FAMS, PAIR_COUNT), dtype=np.uint8)
    tri_all = np.empty((N_FAMS, S3), dtype=np.int8)
    four_all = np.empty((N_FAMS, S4), dtype=np.int8)
    m6_all = np.empty((N_FAMS, 3), dtype=np.int16)

    a6 = cols_6 * w_vec[:, None]
    ata6 = a6.T @ a6 + 2.0 * np.eye(3)
    w6_prior = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    def fit_batch(fams, has_spans):
        k = len(fams)
        inits = np.empty((GROUPS + PAIR_COUNT + S3 + S4, k), dtype=np.float32)
        y_b = np.empty((n_rows, k), dtype=np.float32)
        for col_i, fi in enumerate(fams):
            y_b[:, col_i] = np.concatenate([truth[:, fi], truth[:, fi] - 1.0])
            if has_spans:
                p_init, r0, _ = load_fam_r0_r1(fi)
                sel3 = idx3.keys[kp3]
                i3 = (np.bincount(sel3, r0[kp3], minlength=S3) / (np.bincount(sel3, minlength=S3) + 3.0)).astype(np.float32)
                r1_act = (r0 - np.where(kp3, i3[idx3.keys], np.float32(0.0))).astype(np.float32)
                sel4 = idx4.keys[kp4]
                i4 = (np.bincount(sel4, r1_act[kp4], minlength=S4) / (np.bincount(sel4, minlength=S4) + 4.0)).astype(np.float32)
                inits[:, col_i] = np.concatenate([p_init, i3, i4])
            else:
                inits[:, col_i] = np.concatenate([pair_init_u, t_univ_prior, f_univ_prior])
        p3, p4 = (1.2, 1.5) if has_spans else (1.8, 2.2)
        pen = np.repeat(np.array([0.3, 0.9, p3, p4], np.float32), [GROUPS, PAIR_COUNT, S3, S4])
        ry = (y_b - x_raw @ inits) * w_vec[:, None]
        cols = inits + solve_cg(x_w, ry, pen, steps=56, tx=tx_w, col_sq=col_sq_w)

        for col_i, fi in enumerate(fams):
            col = cols[:, col_i]
            pf = col[COARSE] + col[GROUPS:off]
            pq_u8 = np.clip(np.rint(pf * 64.0) + 64.0, 0, 255).astype(np.uint8)
            tq_i8 = np.clip(np.rint(col[off : off + S3] * 64.0), -128, 127).astype(np.int8)
            fq_i8 = np.clip(np.rint(col[off + S3 :] * 64.0), -128, 127).astype(np.int8)
            pair_all[fi] = pq_u8
            tri_all[fi] = tq_i8
            four_all[fi] = fq_i8

            pq_f = (pq_u8.astype(np.float32) - 64.0) / 64.0
            tq_f = tq_i8.astype(np.float32) / 64.0
            fq_f = fq_i8.astype(np.float32) / 64.0
            fx = pq_f[p_left] + pq_f[p_right] + np.where(kp3, tq_f[idx3.keys], np.float32(0.0)) + np.where(kp4, fq_f[idx4.keys], np.float32(0.0))
            s1 = np.add.reduceat(np.append(fx, np.float32(0.0)), ptr[:-1]); s1[zero_mask] = 0.0
            rt = (y_b[:, col_i] - s1) * w_vec
            w6_f = w6_prior + np.linalg.solve(ata6, a6.T @ (rt - a6 @ w6_prior))
            m6_all[fi] = np.array([
                int(round(float(w6_f[0]) * 64.0)),
                int(round(float(w6_f[1]) * float(sc6_23[0]) * 4096.0)),
                int(round(float(w6_f[2]) * float(sc6_23[1]) * 4096.0)),
            ], dtype=np.int16)

    for start in range(0, len(span_fams), 6):
        batch = span_fams[start : start + 6]
        tb = time.monotonic()
        fit_batch(batch, has_spans=True)
        print(f"  Fitted exact-span batch {[PROFILES[i][0] for i in batch]} in {time.monotonic()-tb:.1f}s")

    total_only_fams = [fi for fi in range(N_FAMS) if fi not in span_set]
    tb = time.monotonic()
    fit_batch(total_only_fams, has_spans=False)
    print(f"  Fitted total-only/proxy batch {[PROFILES[i][0] for i in total_only_fams]} in {time.monotonic()-tb:.1f}s")

    # 5. Pack src/v3/shared.bin (de-interleaved) & src/v3/families.bin (MST parent-delta)
    comb_u8 = np.hstack([pair_all, tri_all.view(np.uint8), four_all.view(np.uint8)])
    order, parent = build_mst(comb_u8)
    print("MST parent-delta tree (first 12):", [(PROFILES[v][0], PROFILES[parent[v]][0] if parent[v] != 255 else "ROOT") for v in order[:12]])

    shared_bytes = (
        MAGIC
        + struct.pack("<IIII", 1, S3, S4, S6)
        + t3.tobytes()
        + t4.tobytes()
        + t6.tobytes()
        + u6_1_i8.tobytes()
        + u6_23_q[:, 0].tobytes()
        + u6_23_q[:, 1].tobytes()
    )

    fam_bytes = (
        MAGIC
        + struct.pack("<IIII", 1, N_FAMS, S3, S4)
        + m6_all.astype("<i2").tobytes()
        + bytes(order)
        + bytes(parent)
        + encode_mst_delta(pair_all, order, parent)
        + encode_mst_delta(tri_all.view(np.uint8), order, parent)
        + encode_mst_delta(four_all.view(np.uint8), order, parent)
    )

    # Verify lossless MST round-trip
    def check_mst(encoded, expected):
        stride = expected.shape[1]
        rec = np.zeros_like(expected)
        for pos, fam in enumerate(order):
            chunk = np.frombuffer(encoded, dtype=np.uint8, offset=pos * stride, count=stride)
            par = parent[fam]
            if par == 255:
                rec[fam] = chunk
            else:
                rec[fam] = ((rec[par].astype(np.uint16) + chunk.astype(np.uint16)) & 255).astype(np.uint8)
        assert np.array_equal(rec, expected), "MST round-trip mismatch!"

    hdr_len = 20 + N_FAMS * 6 + N_FAMS * 2
    p_len = N_FAMS * PAIR_COUNT
    t_len = N_FAMS * S3
    check_mst(fam_bytes[hdr_len : hdr_len + p_len], pair_all)
    check_mst(fam_bytes[hdr_len + p_len : hdr_len + p_len + t_len], tri_all.view(np.uint8))
    check_mst(fam_bytes[hdr_len + p_len + t_len :], four_all.view(np.uint8))

    out_dir = args.out
    if args.check:
        assert (out_dir / "shared.bin").read_bytes() == shared_bytes, "shared.bin differs"
        assert (out_dir / "families.bin").read_bytes() == fam_bytes, "families.bin differs"
        print("CHECK OK: regenerated src/v3 binaries match bit-for-bit!")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "shared.bin").write_bytes(shared_bytes)
        (out_dir / "families.bin").write_bytes(fam_bytes)

    z6_s, z9_s = len(zlib.compress(shared_bytes, 6)), len(zlib.compress(shared_bytes, 9))
    z6_f, z9_f = len(zlib.compress(fam_bytes, 6)), len(zlib.compress(fam_bytes, 9))
    z6_all = len(zlib.compress(shared_bytes + fam_bytes, 6))
    z9_all = len(zlib.compress(shared_bytes + fam_bytes, 9))
    print(f"\nExported src/v3 in {time.monotonic()-t0:.1f}s:")
    print(f"  shared.bin  : raw={len(shared_bytes)/1048576:5.2f} MiB | z6={z6_s/1048576:5.2f}M | z9={z9_s/1048576:5.2f}M | sha256={hashlib.sha256(shared_bytes).hexdigest()[:16]}")
    print(f"  families.bin: raw={len(fam_bytes)/1048576:5.2f} MiB | z6={z6_f/1048576:5.2f}M | z9={z9_f/1048576:5.2f}M | sha256={hashlib.sha256(fam_bytes).hexdigest()[:16]}")
    print(f"  TOTAL (26f) : raw={(len(shared_bytes)+len(fam_bytes))/1048576:5.2f} MiB | z6={z6_all/1048576:5.2f}M | z9={z9_all/1048576:5.2f}M")


if __name__ == "__main__":
    main()
