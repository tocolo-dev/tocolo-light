"""Fit direct byte-pair rates for the 32-byte speed setting on fitting data only.

Entries are conditional token densities, including contextual smoothing learned
from 4 fixed-width windows. Pairs here are raw UTF-8 bytes, not decoded scalars.
"""

import json
import re

import numpy as np
from profiles import PANEL, PROFILES, ROOT


def single(c):
    if 97 <= c <= 122:
        return 0
    if 65 <= c <= 90:
        return 1
    if 48 <= c <= 57:
        return 2
    if c == 32:
        return 3
    if c == 10:
        return 4
    if c == 9:
        return 5
    if c == 95:
        return 6
    if c in b"\"'`":
        return 7
    if c in b"-/\\":
        return 8
    if c == 46:
        return 9
    if c in b"{}()[]":
        return 10
    if c in b",:;":
        return 12
    if 33 <= c <= 126:
        return 11
    if c < 128:
        return 13
    if c < 192:
        return 14
    if c < 196:
        return 15
    if c < 208:
        return 16
    if c < 212:
        return 17
    if c < 214:
        return 18
    if c < 216:
        return 19
    if c < 224:
        return 20
    if c < 227:
        return 21 + c - 224
    if c == 227:
        return 24
    if c < 234:
        return 25
    if c < 238:
        return 26
    if c < 240:
        return 27
    return 28


def pairmap():
    # Preserve categorical ASCII transitions and the first fit's learned
    # letter groups. Bin the first continuation byte after a UTF-8 lead.
    # Consecutive continuation bytes use the upper three payload bits each.
    text = (ROOT / "src/pairs.rs").read_text()
    lower, upper = [
        np.array(list(map(int, re.findall(r"\d+", t.split("];")[0]))))
        for t in text.split("= [")[1:]
    ]

    def pair(x, y):
        a, b = single(x), single(y)
        if (a, b) == (0, 0):
            return 900 + lower[(x - 97) * 26 + y - 97]
        if (a, b) == (1, 0):
            return 936 + upper[(x - 65) * 26 + y - 97]
        if (a, b) == (1, 1):
            return 948 + upper[(x - 65) * 26 + y - 65]
        if a >= 15 and b == 14:
            return 960 + (x - 192) * 8 + (y - 128) // 8
        if a == b == 14:
            return 1500 + (x - 128) // 8 * 8 + (y - 128) // 8
        return a * 30 + b

    return np.unique(
        [pair(x, y) for y in range(256) for x in range(256)], return_inverse=True
    )[1].reshape(-1)


POSITIONS = (24, 93, 151, 217)
WIDTH = 8
SCALE = 4096


def docs():
    p = ROOT / "target/lab/train"
    meta = np.array(json.loads((p / "groups.json").read_bytes()), dtype=object)
    raw = [json.loads(x).encode() for x in (p / "texts.jsonl").open()]
    y = np.loadtxt(p / "labels.tsv")
    return meta, raw, y


def design(raw, pair, N, L):
    lens = np.array([len(r) for r in raw])
    byte = np.frombuffer(b"".join(raw), np.uint8).astype(int)
    off = np.cumsum(lens) - lens
    pos = (
        np.arange(N) * L
        + ((lens[:, None] - N * L) * np.array(POSITIONS)) // 256
        + off[:, None]
    )
    ids = pos[:, :, None] + np.arange(L - 1)
    value = pair[byte[ids] + (byte[ids + 1] << 8)].reshape(len(raw), -1)
    x = np.zeros((len(lens), pair.max() + 2))
    np.add.at(x, (np.arange(len(lens))[:, None], value), 1 / (N * (L - 1)))
    x[:, -1] = 1 / lens
    return x


def make():
    N, L = len(POSITIONS), WIDTH
    meta, raw, y = docs()
    pair = pairmap()
    keep = (meta[:, 0] == "fit") & np.array(
        [len(r) > L * N and not r.isdigit() and len(set(r)) > 1 for r in raw]
    )
    raw = [r for r, q in zip(raw, keep) if q]
    lens = np.array([len(r) for r in raw])
    x = design(raw, pair, N, L)
    meta = meta[keep]
    y = y[keep]
    return pair, meta, lens, x, y


def learn(meta, lens, x, y):
    # This regression predicts token density from what is visible to tiny
    # mode. Long passages have more influence, with diminishing returns.
    # Unseen byte pairs back off to 0.365 tokens/byte before quantization.
    q = meta[:, 1]
    w = np.clip((lens / 128) ** 0.25, 0.8, 1.8)
    w[np.isin(q, ["writing", "language", "prose", "technical", "messages"])] *= 1.35
    w[np.isin(q, ["short", "runs", "transition", "mono", "whitespace", "random"])] *= (
        0.70
    )
    d = y / lens[:, None]
    used = (x != 0).any(axis=0)
    x = x[:, used]
    for _ in range(2):
        penalty = np.full(x.shape[1], 0.07)
        penalty[-1] = 0.02
        a = x * w[:, None]
        rhs = d * w[:, None]
        scale = np.linalg.solve(
            a.T @ a + np.diag(penalty), a.T @ rhs + penalty[:, None] * 0.365
        )
        scale[:-1] = np.clip(scale[:-1], 0, 1.2)
        err = np.abs(x @ scale - d)[:, :PANEL].mean(axis=1)
        w *= np.minimum(1, (0.032 / err.clip(0.0001)) ** 0.5)
    r = np.full((len(used), len(PROFILES)), 0.365)
    r[used] = scale
    return r


def generate():
    pairs, meta, lens, x, y = make()
    rates = learn(meta, lens, x, y)
    pairs_per_text = len(POSITIONS) * (WIDTH - 1)
    values = np.rint(rates[:-1] * SCALE / pairs_per_text)
    offsets = np.rint(rates[-1] * SCALE)
    if (
        values.min() < 0
        or values.max() > 255
        or offsets.min() < 0
        or offsets.max() > 65535
    ):
        raise ValueError("Review tiny fixed point scale")
    assert rates.shape[1] == len(PROFILES)
    # Expand at build time so the hot path needs only one indexed
    # load per pair. A counter accesses a single 64 KiB row.
    (ROOT / "src/density.bin").write_bytes(
        pairs.astype("<u2").tobytes() + values.T.astype("u1").tobytes()
    )
    with (ROOT / "src/density.rs").open("w") as f:
        f.write(
            "// Generated by lab/tiny.py. One Q12 contribution per raw byte pair.\n"
        )
        f.write(
            f"pub(crate) const POSITIONS: [usize; {len(POSITIONS)}] = {list(POSITIONS)};\n"
        )
        f.write(f"pub(crate) const WIDTH: usize = {WIDTH};\n")
        f.write(
            f"#[rustfmt::skip]\npub(crate) const OFFSETS: [u16; {len(PROFILES)}] = [\n"
        )
        for (name, _, _), offset in zip(PROFILES, offsets, strict=True):
            f.write(f"    {int(offset)}, // {name}\n")
        f.write("];\n")


if __name__ == "__main__":
    generate()
