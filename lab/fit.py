"""Fit small additive per-family scoring rules with regularized least squares."""

import json
import subprocess

import numpy as np
from corpus import OUT
from profiles import PANEL, PROFILES, ROOT

SCALE = 4096


def extract(corpus):
    binary = OUT / "extract"
    subprocess.run(
        ["rustc", "--edition", "2024", "-O", ROOT / "lab/extract.rs", "-o", binary],
        check=True,
    )
    with (
        open(corpus / "texts.bin", "rb") as src,
        open(corpus / "features.bin", "wb") as out,
    ):
        subprocess.run([binary], stdin=src, stdout=out, check=True)


def load(name):
    path = OUT / name
    extract(path)
    meta = np.array(json.loads((path / "groups.json").read_bytes()), dtype=object)
    labels = np.loadtxt(path / "labels.tsv", dtype=np.float64)
    features = (
        np.fromfile(path / "features.bin", dtype="<u4")
        .reshape(len(meta), -1)
        .astype(np.float64)
    )
    return meta, features, labels


def priors(n):
    # Sensible defaults for unseen features. Common events have ample support
    # and their weights will primarily reflect the reference counters.
    values = np.zeros(n)
    for before in range(14):
        for after in range(14):
            if after == 3:
                value = 0.08
            elif before == after:
                value = 0.47
            elif before == 1 and after == 0:
                value = 0.22
            elif 6 <= before <= 12 and 6 <= after <= 12:
                value = 0.45
            else:
                value = 0.9
            values[before * 14 + after] = value
    values[196:232] = 0.13
    values[232:244] = 0.22
    values[244:256] = 0.5
    values[256:271] = 0.88
    values[270] = 0
    values[286:301] = 0
    values[301:315] = 0.75
    values[316:444] = 0.3
    values[444:478] = [
        0.9,
        0.65,
        0.75,
        1.3,
        0.55,
        0.5,
        0.65,
        0.6,
        0.7,
        0.85,
        0.9,
        1.5,
        0.68,
        1.1,
        2.0,
        0.7,
        1.0,
        0.75,
        1.65,
        1.5,
        1.7,
        0.9,
        0.78,
        0.8,
        0.9,
        1.05,
        0.8,
        2.3,
        1.8,
        1.8,
        2.25,
        3.2,
        2.8,
        1.8,
    ]
    values[492:500] = [0.9, 0.9, 1.2, 1.5, 1.1, 1.1, 0.9, 1.5]
    return values


def boxed_solve(matrix, rhs, lo, hi):
    # Solve each bounded ridge problem using the (small) set of tight bounds.
    inverse = np.linalg.inv(matrix)
    start = inverse @ rhs
    result = start.copy()
    for j in range(start.shape[1]):
        free = start[:, j]
        low, high = lo[:, j], hi[:, j]
        x = result[:, j]
        lower = free < low
        upper = free > high
        for _ in range(100):
            active = lower | upper
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            target = np.where(lower[idx], low[idx], high[idx])
            multipliers = np.linalg.solve(inverse[np.ix_(idx, idx)], target - free[idx])
            x[:] = free + inverse[:, idx] @ multipliers
            x[idx] = target
            # A positive multiplier pushes up from a lower bound.
            release = (np.where(lower[idx], 1.0, -1.0) * multipliers < -1e-9) & (
                low[idx] < high[idx]
            )
            if np.any(release):
                lower[idx[release]] = False
                upper[idx[release]] = False
                continue
            if not np.any((x < low) | (x > high)):
                break
            lower |= x < low
            upper |= x > high
        else:
            raise RuntimeError("Bounded regression did not converge")
    return np.clip(result, lo, hi)


def fit(x, y, groups):
    base = np.tile(priors(x.shape[1])[:, None], (1, y.shape[1]))
    # Uncommon scalars may not occur in natural passages. Back off to their
    # tier's mean costs, separate from the common word-in-context rates.
    tier_priors = np.loadtxt(OUT / "tier-priors.tsv")
    tier_priors[:, 2] -= 1  # Claude legacy adds a leading cost to isolated symbols.
    tier_priors[:, 13] = np.minimum(tier_priors[:, 13], 3.0)
    base[480:492] = tier_priors
    w = 1.0 / np.sqrt(4 + y[:, :PANEL].mean(axis=1))
    # Avoid letting long, readily generated samples dictate the cost of prose.
    w[np.isin(groups, ["short", "random", "runs", "whitespace", "transition"])] *= 0.55
    shape = (x.shape[1], y.shape[1])
    lo = np.zeros(shape)
    hi = np.full(shape, 1.25)
    lo[271:301] = -0.35  # end-of-string and ASCII to non-ASCII adjustments
    lo[444:478] = 0.10
    hi[444:478] = 3.9
    lo[480:492] = 0.1
    hi[480:492] = 4.0
    lo[492:500] = 0.1
    hi[492:500] = 3.0
    lo[500:511] = -0.8
    lo[511:521] = -3.0
    hi[511:521] = 3.0
    lo[196:232] = 0.026
    hi[196:232] = 0.88
    for row, truth in zip(x[groups == "mono"], y[groups == "mono"]):
        ident = np.argmax(row)
        lo[ident] = hi[ident] = truth / 768
    lo[30] = hi[30] = lo[316 + ord("0")]
    w[groups == "mono"] = 0
    w[np.isin(groups, ["language", "prose", "technical"])] *= 1.4
    w[np.isin(groups, ["writing"])] *= 1.8
    w[groups == "brief"] *= 1.1
    penalty = np.ones(x.shape[1]) * 3.0
    penalty[444:] = 2.0
    penalty[480:492] = 14.0
    for k in range(4):
        a = x * w[:, None]
        b = y * w[:, None]
        coef = boxed_solve(
            a.T @ a + np.diag(penalty), a.T @ b + penalty[:, None] * base, lo, hi
        )
        if k < 3:
            err = np.abs(x @ coef - y)[:, :PANEL].mean(axis=1)
            w = w * np.minimum(
                1.0,
                np.sqrt(
                    (1.5 + 0.04 * y[:, :PANEL].mean(axis=1)) / np.maximum(err, 0.001)
                ),
            )
    return np.rint(coef * SCALE).astype(np.int32)


def save(coef):
    assert coef.max() < 32768 and coef.min() >= -32768
    with open(ROOT / "src/weights.rs", "w") as f:
        f.write("// Generated by lab/fit.py. Signed coefficients in 1/4096 tokens.\n")
        f.write(
            "#[rustfmt::skip]\npub(crate) static WEIGHTS: [[i16; super::scan::FEATURES]; "
        )
        f.write(str(len(PROFILES)) + "] = [\n")
        for (family, _, _), row in zip(PROFILES, coef.T, strict=True):
            f.write(f"    [ // {family}\n")
            f.writelines(
                "        " + ", ".join(f"{v:5}" for v in row[i : i + 16]) + ",\n"
                for i in range(0, len(row), 16)
            )
            f.write("    ],\n")
        f.write("];\n")


if __name__ == "__main__":
    meta, x, y = load("train")
    mask = meta[:, 0] == "fit"
    coefs = fit(x[mask], y[mask], meta[mask, 1])
    save(coefs)
    from correct import generate

    generate(meta, x, y, coefs, SCALE)
    print("Generated base weights and sparse corrections. Run lab/tiny.py next.")
