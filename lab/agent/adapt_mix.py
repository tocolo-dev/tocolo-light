"""Replay the identical integer optimizer with extra general calibration examples."""

import argparse
import struct
import subprocess

import adapt_fit as fit
import adapt_inputs as inputs
import adapt_screen as screen
import numpy as np
from build import digest, put
from cache_lab import TRAIN
from residual_cases import pin
from traces import HERE
from truth import MODELS

ROOT = fit.ROOT / "mixed"
PINS = HERE / "adapt_mix.json"
MIXED = tuple("mix-" + k for k in fit.VARIANTS)


def extra():
    # Reconstruct UTF-8 bytes at positions 0,2,... directly from the
    # original packed windows. Keep the previous raw token counts.
    files = inputs.read(TRAIN / "inputs.json")
    for name in ("targets.npz", "windows.npy"):
        assert digest(TRAIN / name) == files[name]
    windows = np.load(TRAIN / "windows.npy", mmap_mode="r")
    with np.load(TRAIN / "targets.npz") as data:
        n, ptr = data["lengths"], data["ptr"]
        y = data["y"][:, MODELS]
    assert len(n) == 894014 and len(windows) == 95138739
    assert n.max() <= 65536
    selected = np.flatnonzero(n >= 256)
    for i in selected:
        words = windows[ptr[i] : ptr[i + 1]]
        b = (words >> 16).astype("<u2").tobytes()[: n[i]]
        assert len(b) == n[i] and b.decode()
        labels = y[i].astype(int)
        assert (labels == y[i]).all()
        yield b, labels


def create():
    original = fit.DATA.read_bytes()
    num = struct.unpack("<I", original[:4])[0]
    assert num == inputs.spec()["calibration"]["turns"]
    contents = bytearray(original)
    count = size = 0
    for b, labels in extra():
        contents.extend(struct.pack("<6I", len(b), *labels))
        contents.extend(b)
        count += 1
        size += len(b)
    struct.pack_into("<I", contents, 0, num + count)
    put(ROOT / "input.bin", contents)
    print("extra training examples", count, "bytes", size, flush=True)
    return count, size


def info():
    return {
        "agent": digest(fit.PINS),
        "training": digest(ROOT / "input.bin"),
        "tables": {k: digest(fit.path(k)) for k in MIXED},
    }


def check():
    fit.verify()
    assert inputs.read(PINS)["hashes"] == info()
    assert (
        (ROOT / "errors.bin").read_bytes().startswith(fit.path("errors").read_bytes())
    )
    for i in MODELS:
        prior = fit.table("original", i)
        for k in MIXED:
            d = fit.table(k, i) - prior
            assert abs(d).max() <= 16 and d.any()
            if k.startswith("mix-pair-"):
                assert not d[65536:].any()
            elif k.startswith("mix-hash-"):
                assert not d[:65536].any()


def train(jobs):
    fit.verify()
    count, size = create()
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
    subprocess.run(
        [exe, ROOT / "input.bin", fit.BASE, ROOT, str(jobs), *fit.VARIANTS], check=True
    )
    pin(
        PINS, {"additional_examples": count, "additional_bytes": size, "hashes": info()}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("fit", "screen", "check"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    if args.op == "fit":
        train(args.jobs)
    check()
    if args.op == "screen":
        screen.screen(args.jobs, ("original", *MIXED), "mix")
