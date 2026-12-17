"""Fit integer byte-pair rates and four-byte context corrections offline.

Only the two dedicated v2 calibration directories are used here.
The sparse matrices and floating point optimizer never ship with the core.
"""

import argparse
import hashlib
import json
import string
from pathlib import Path
from time import monotonic

import numpy as np
import scipy.sparse as sp
from profiles import PROFILES, ROOT

LAB = ROOT / "target/lab/v2"
FIT = LAB / "fit"
HASH_BITS = 17
PAIR_COUNT = 1 << 16
CONTEXT_COUNT = 1 << HASH_BITS
CLASS_COUNT = 17
SEPARATOR = b"\xff" * 3
INPUTS = {
    "groups.json": "547c208fe7b9aa1dcf1ebe4c1cb31173a1103d543bfe511db2c53839e85cefc5",
    "labels.tsv": "39c7b844905eb4bec2cbfd4045ad8fbd830a66bffb12e7133a059d238d0ffc31",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
    "texts.jsonl": "a696e745731fe3e55c715e457bf7b817b3f247e11d0df1bcfbf28b4c16b99f53",
}
FORMATS = {
    "groups.json": "dccda9d686f99ea1d98abc44e2e7620e7d922454774e4a6d62c34ddc18698397",
    "labels.tsv": "e12ed345a13d2e1600a6df78a1c7d87ba97f7ead7b0b9684aa21ca7c65aee555",
    "methods.tsv": INPUTS["methods.tsv"],
    "texts.jsonl": "dff576d0aa7b45a3a4d7865551adec6403dbebdaf989fd37596895480f609abb",
}
BASE_TABLES = {
    "context.bin": "7f5e63ae3bd498b786c4a4a6896536b9dfc8b01ad2609c8bfbc8b973e15d9afc",
    "fast.bin": "ffc5e4a99ae511e879c085285bbeb1fdffd4d08b29302485e2871d048cb3ec15",
}


def group(b):
    """Coarse prior for pairs too rare to get reliable individual rates."""
    if b == 255:
        return 0
    if b == 32:
        return 1
    if 97 <= b <= 122:
        return 2
    if 65 <= b <= 90:
        return 3
    if 48 <= b <= 57:
        return 4
    if b in (10, 13):
        return 5
    if b == 9:
        return 6
    if b in b",;:.":
        return 7
    if b in b"()[]{}":
        return 8
    if b in (34, 39):
        return 9
    if b == 95:
        return 10
    if b < 32 or b == 127:
        return 16
    if b < 128:
        return 11
    if b < 192:
        return 12
    if b < 224:
        return 13
    if b < 240:
        return 14
    return 15


CLS = np.array([group(b) for b in range(256)], dtype=np.int32)
COARSE = (CLS[:, None] * CLASS_COUNT + CLS[None, :]).ravel()
GROUPS = CLASS_COUNT**2


def design(texts, step):
    """Mirror the Rust windows on bytes, padding only the true input ends."""
    # Each input has n + 3 four-byte windows and n + 1 pair windows.
    # The low byte is the oldest. No 0xff can occur in well formed UTF-8.
    n = np.array([len(t) + 3 for t in texts], np.int32)
    ends = n.cumsum(dtype=np.int32)
    raw = SEPARATOR + SEPARATOR.join(texts) + SEPARATOR
    w = np.ndarray((len(raw) - 3,), "<u4", raw, strides=(1,))
    keep = np.ones(len(w), dtype=bool)
    keep[ends - 1] = False
    keep[ends - 2] = False
    # For Fast, successive pairs are disjoint. Keep both outer pairs
    # even when the length is odd, and retain every other context window.
    if step == 2:
        local = np.arange(len(w), dtype=np.int32) - np.repeat(ends - n, n)
        odd = (local & 1).astype(bool)
        keep &= odd
        keep[ends - n] = True
        keep[ends - 3] = True
        w_context = w[odd]
    else:
        w_context = w
    pairs = (w[keep] >> 16).astype(np.int32)
    pair_counts = (n - 3) // step + (2 if step == 2 else 1)

    def sparse(indices, width, counts):
        v = np.ones(len(indices), dtype=np.float32)
        ptr = np.empty(len(counts) + 1, np.int32)
        ptr[0] = 0
        counts.cumsum(out=ptr[1:])
        x = sp.csr_matrix((v, indices, ptr), shape=(len(texts), width))
        x.sum_duplicates()
        return x

    keys = (w_context * np.uint32(0x9E3779B9)) >> (32 - HASH_BITS)
    return sp.hstack(
        [
            sparse(COARSE[pairs], GROUPS, pair_counts),
            sparse(pairs, PAIR_COUNT, pair_counts),
            sparse(keys.astype(np.int32), CONTEXT_COUNT, n // step),
        ],
        format="csr",
    )


def weights(y, kinds):
    # One set of example weights shared by all profiles. Balance short and
    # long inputs, emphasizing real phrases over isolated or generated probes.
    w = 1 / np.sqrt(3 + y.mean(axis=1))
    for factor, groups in [
        (
            0.35,
            "short random runs whitespace transition mono numeric rare nonword period",
        ),
        (1.5, "writing prose technical brief language"),
        (0.75, "mix"),
        (0.6, "gibberish symbol values repeat edges control icon"),
        (1.15, "wiki"),
        (1.4, "sentence"),
        (1.2, "classical program"),
        (0.25, "start inner capstart cap"),
    ]:
        w[np.isin(kinds, groups.split())] *= factor
    return w


def solve(x, y, penalty, steps=56):
    """Jacobi-preconditioned conjugate gradients on weighted ridge normal equations.

    All right-hand sides use the same design. Keep matrix products sparse and
    solve all profiles together. Fixed iterations make reruns deterministic
    in the pinned environment.
    """
    tx = x.T.tocsr()
    inv = 1 / (np.asarray(tx.multiply(tx).sum(axis=1)).ravel() + penalty)
    coeff = np.zeros((x.shape[1], y.shape[1]), np.float32)
    residual = tx @ y
    direction = residual * inv[:, None]
    norm = (direction * residual).sum(axis=0)
    t = monotonic()
    for i in range(steps):
        product = tx @ (x @ direction) + penalty[:, None] * direction
        alpha = norm / np.maximum((direction * product).sum(axis=0), 1e-18)
        coeff += alpha * direction
        residual -= alpha * product
        z = inv[:, None] * residual
        new = (residual * z).sum(axis=0)
        direction = z + direction * (new / np.maximum(norm, 1e-18))
        norm = new
        if (i + 1) % 8 == 0:
            print(i + 1, round(monotonic() - t, 2), flush=True)
    if not np.isfinite(coeff).all():
        raise ValueError("Numerical failure")
    return coeff


def export(coef):
    # Materialize the backoff before inference, allowing one direct pair load.
    pair = coef[COARSE] + coef[GROUPS : GROUPS + PAIR_COUNT]
    fixed = np.rint(pair.T * 4096)
    if fixed.max() > 32767 or fixed.min() < -32768:
        raise ValueError("Pair overflow")
    data = fixed.astype("<i2").tobytes()
    correction = coef[GROUPS + PAIR_COUNT :]
    # A signed byte is sufficient for the residual channel.
    packed = np.rint(correction.T * 32)
    if packed.min() < -128 or packed.max() > 127:
        raise ValueError("Context overflow")
    data += packed.astype("i1").tobytes()
    return data


def calibration(folder, expected):
    for file, digest in expected.items():
        if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {folder / file}")
    kinds = np.array(json.loads((folder / "groups.json").read_bytes()), dtype=object)
    y = np.loadtxt(folder / "labels.tsv", dtype=np.float32)
    assert y.shape == (len(kinds), len(PROFILES)) and np.all(y >= 0)
    w = weights(y, kinds)
    with (folder / "texts.jsonl").open() as raw:
        texts = [json.loads(line).encode() for line in raw]
    assert len(texts) == len(kinds) and all(texts)
    return texts, y, w


def batches(texts, step):
    for i in range(0, len(texts), 16000):
        yield design(texts[i : i + 16000], step)


def refine(data, step, splits):
    """Update only adjacent punctuation, digit and line delimiter costs.

    Lock both the class prior and the four-byte table. Regress the residual
    from the already quantized baseline on the two calibration splits.
    """
    n = len(PROFILES)
    size = n * PAIR_COUNT
    pair = np.frombuffer(data, dtype="<i2", count=size).reshape(n, -1)
    ctx = np.frombuffer(data, dtype="i1", offset=2 * size).reshape(n, -1)
    base = np.vstack(
        [
            np.zeros((GROUPS, n), dtype=np.float32),
            pair.T.astype(np.float32) / 4096,
            ctx.T.astype(np.float32) / 32,
        ]
    )
    chars = (string.digits + string.punctuation + "\t\n\r").encode()
    ids = np.array(sorted(lo + hi * 256 for lo in chars for hi in chars))
    assert len(ids) == 2025
    matrices, residuals = [], []
    for texts, y, w in splits:
        parts, pred = [], []
        for x in batches(texts, step):
            pred.append(x @ base)
            parts.append(x[:, GROUPS + ids])
        m = sp.vstack(parts, format="csr")
        m.data *= np.repeat(w, np.diff(m.indptr))
        matrices.append(m)
        residuals.append((y - np.concatenate(pred)) * w[:, None])
    change = solve(
        sp.vstack(matrices, format="csr"),
        np.concatenate(residuals),
        np.full(len(ids), 12, dtype=np.float32),
        steps=36,
    )
    corrected = pair.astype(np.int32)
    corrected[:, ids] += np.rint(change.T * 4096).astype(np.int32)
    if corrected.max() > 32767 or corrected.min() < -32768:
        raise ValueError("Adjusted pair overflow")
    return corrected.astype("<i2").tobytes() + data[2 * size :]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--output", type=Path, default=LAB)
    args = cli.parse_args()
    fit = calibration(FIT, INPUTS)
    formats = calibration(LAB / "formats", FORMATS)
    texts, y, w = fit
    penalty = np.repeat(
        np.array([0.3, 0.9, 1.2], np.float32), [GROUPS, PAIR_COUNT, CONTEXT_COUNT]
    )
    for step, name in [(2, "fast.bin"), (1, "context.bin")]:
        x = sp.vstack(list(batches(texts, step)), format="csr")
        x.data *= np.repeat(w, np.diff(x.indptr))
        print(name, x.shape, x.nnz, flush=True)
        coef = solve(x, y * w[:, None], penalty)
        data = export(coef)
        del x
        if hashlib.sha256(data).hexdigest() != BASE_TABLES[name]:
            raise ValueError(f"First-stage {name} differs")
        data = refine(data, step, (fit, formats))
        if args.check:
            if data != (ROOT / "src/v2" / name).read_bytes():
                raise ValueError(f"Regenerated {name} differs")
        else:
            args.output.mkdir(exist_ok=True, parents=True)
            (args.output / name).write_bytes(data)
        print(name, len(data), hashlib.sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
