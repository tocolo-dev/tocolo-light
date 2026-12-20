"""Fit pack variants offline. Validate the integer design and exported cells."""

import argparse
import struct
import subprocess

import adapt_inputs as inputs
import adapt_labels
import numpy as np
import residual_fit
import residuals
from build import digest, put
from cache_lab import LAB
from labels import PROFILES
from residual_cases import pin
from traces import HERE
from truth import MODELS

ROOT = inputs.OUT / "fit"
BASE = ROOT / "original.bin"
DATA = ROOT / "input.bin"
PINS = HERE / "adapt_fit.json"
VARIANTS = tuple(
    f"{mode}-{penalty}"
    for mode in ("pair", "hash", "all")
    for penalty in ("0.25", "1", "4", "16", "64", "256")
)


def original(i):
    return LAB / "plain" / (PROFILES[i][0] + "-plain128.tlp")


def path(k):
    if k.startswith("mix-"):
        assert k[4:] in VARIANTS
        return ROOT / "mixed" / (k[4:] + ".bin")
    tag, _, variant = k.partition("-")
    if tag in {"teacher", "blend", "floor", "band"}:
        assert variant in VARIANTS
        return ROOT / tag / (variant + ".bin")
    assert k in VARIANTS or k in ("original", "errors")
    return ROOT / (k + ".bin")


def table(k, i):
    data = np.fromfile(
        path(k), dtype="u1", count=131072, offset=MODELS.index(i) * 131072
    )
    assert len(data) == 131072
    return np.r_[data[:65536].astype("i2") - 64, data[65536:].view("i1").astype("i2")]


def info():
    return {
        "labels": digest(adapt_labels.PINS),
        "originals": {str(i): digest(original(i)) for i in MODELS},
        "source": digest(HERE / "adapt_fit.rs"),
        "fits": {k: digest(path(k)) for k in ("original", "errors", *VARIANTS)},
    }


def verify():
    assert info() == inputs.read(PINS)


def fit(jobs):
    data = inputs.training()
    y = adapt_labels.labels()
    coeff = b"".join(original(i).read_bytes()[8:] for i in MODELS)
    assert len(coeff) == len(MODELS) * 131072
    put(BASE, coeff)
    for i in MODELS:
        np.testing.assert_array_equal(
            table("original", i), np.concatenate(residual_fit.scores(i))
        )
    header = struct.Struct("<6I")
    content = bytearray(struct.pack("<I", len(data)))
    for s, row in zip(data, y, strict=True):
        b = s.encode()
        content.extend(header.pack(len(b), *row))
        content.extend(b)
    put(DATA, content)
    exe = inputs.OUT / "solver"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "-Dwarnings",
            HERE / "adapt_fit.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe, DATA, BASE, ROOT, str(jobs), *VARIANTS], check=True)
    pin(PINS, info())


def score(coeff, x, *, updates=True):
    words, _, starts = x
    base = coeff[words & 65535]
    slot = (words * np.uint32(0x9E3779B9)) >> 16
    terms = base + coeff[slot + 65536]
    if updates:
        terms[starts] *= -1
    return np.add.reduceat(terms, starts, dtype="i8")


def check():
    verify()
    assert len(MODELS) == 5
    data = inputs.training()
    true = adapt_labels.labels()
    raw = np.fromfile(path("errors"), dtype="<i4").reshape(len(data), 2, len(MODELS))
    for start, prefix in enumerate(('x"}\n', '"}\n')):
        rows = [[prefix, s] for s in data]
        x = residuals.points(rows, updates=True)
        for j, i in enumerate(MODELS):
            sums = score(table("original", i), x)
            np.testing.assert_array_equal(64 * true[:, j] - sums, raw[:, start, j])
        print("verified integer residuals", start, raw[:, start, :].size, flush=True)
    for i in MODELS:
        prior = table("original", i)
        for k in VARIANTS:
            d = table(k, i) - prior
            assert abs(d).max() <= 16 and d.any()
            if k.startswith("pair-"):
                assert not d[65536:].any()
            elif k.startswith("hash-"):
                assert not d[:65536].any()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    if args.op == "fit":
        fit(args.jobs)
    check()
