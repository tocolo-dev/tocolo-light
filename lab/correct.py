"""Fit regularized per-character and per-pair offsets after the grouped model.

The design matrix uses actual emitted IDs. Grouped and direct feature counts
cannot drift when the scanner changes. Never fit on validation or evaluation
rows. Rare features back off to the grouped model with a zero adjustment.
"""

import struct
import subprocess

import numpy as np
from corpus import OUT
from profiles import PANEL, PROFILES, ROOT

BASE = 528
SCALARS = BASE + 128 * 128
LIMIT = SCALARS + 0x3000 - 128


def events(mask):
    path = OUT / "train"
    with (
        (path / "texts.bin").open("rb") as src,
        (path / "events.bin").open("wb") as out,
    ):
        subprocess.run([OUT / "extract", "--events"], stdin=src, stdout=out, check=True)
    with (path / "events.bin").open("rb") as f:
        for use in mask:
            count = struct.unpack("<I", f.read(4))[0]
            ids = np.frombuffer(f.read(2 * count), dtype="<u2")
            if len(ids) != count:
                raise ValueError("Truncated feature record")
            if use:
                yield ids
        if f.read(1):
            raise ValueError("Unexpected extra feature record")


def design(rows, lower, upper, limit):
    frequency = np.bincount(np.concatenate(rows), minlength=LIMIT)
    ids = np.arange(lower, upper)
    ids = ids[frequency[ids] >= 40]
    ids = ids[(-frequency[ids]).argsort(kind="stable")[:limit]]
    lookup = np.full(LIMIT, -1)
    lookup[ids] = np.arange(len(ids))
    x = np.zeros((len(rows), len(ids)), np.float64)
    for i, events_in_row in enumerate(rows):
        indices = lookup[events_in_row]
        x[i] = np.bincount(indices[indices >= 0], minlength=len(ids))
    return ids, x


def generate(meta, x, y, coefficients, scale):
    select = (meta[:, 0] == "fit") & ~np.isin(
        meta[:, 1], ["mono", "transition", "short", "runs"]
    )
    prediction = (x[select] @ coefficients) / scale
    y = y[select]
    kinds = meta[select, 1]
    rows = list(events(select))
    deltas = {}
    for lower, upper, limit in [(SCALARS, LIMIT, 720), (BASE, SCALARS, 1400)]:
        ids, features = design(rows, lower, upper, limit)
        mean = y[:, :PANEL].mean(axis=1)
        w = 1 / np.sqrt(4 + mean)
        w[np.isin(kinds, ["random", "whitespace"])] *= 0.6
        w[
            np.isin(kinds, ["writing", "language", "prose", "messages", "translated"])
        ] *= 1.3
        error = np.abs(y - prediction)[:, :PANEL].mean(axis=1)
        w *= np.minimum(1.0, np.sqrt((1.5 + 0.06 * mean) / np.maximum(error, 0.001)))
        a = features * w[:, None]
        b = (y - prediction) * w[:, None]
        correction = np.linalg.solve(a.T @ a + np.eye(len(ids)) * 8, a.T @ b)
        quantized = np.rint(np.clip(correction, -0.25, 0.25) * scale).astype("<i2")
        prediction += (features @ quantized) / scale
        deltas.update(zip(ids, quantized, strict=True))
        del features, a
    with (ROOT / "src/corrections.bin").open("wb") as out:
        for key, row in sorted(deltas.items()):
            assert row.shape == (len(PROFILES),)
            out.write(struct.pack("<H", key))
            out.write(row.tobytes())
