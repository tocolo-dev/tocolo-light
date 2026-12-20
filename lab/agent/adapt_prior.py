"""Regularize agent fits by preserving ordinary-input behavior to different degrees."""

import argparse
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

import adapt_fit as fit
import adapt_inputs as inputs
import adapt_mix as mix
import adapt_screen as screen
import numpy as np
from build import digest, put
from residual_cases import pin
from traces import HERE

RULES = ("teacher", "blend", "floor", "band")
STRENGTHS = ("all-0.25", "all-1", "all-4", "all-16")
VARIANTS = tuple(f"{rule}-{k}" for rule in RULES for k in STRENGTHS)
PINS = HERE / "adapt_prior.json"


def assemble():
    mix.check()
    org = fit.DATA.read_bytes()
    num = struct.unpack_from("<I", org)[0]
    data = (mix.ROOT / "input.bin").read_bytes()
    total = struct.unpack_from("<I", data)[0]
    assert data[4 : len(org)] == org[4:] and total > num
    # The original training residuals are true minus predicted, in
    # 1/64 token units. Average over the two alignments and round once.
    errors = np.fromfile(mix.ROOT / "errors.bin", dtype="<i4").reshape(total, 2, 5)
    prior = errors[num:].sum(axis=1)
    offsets = []
    y = []
    lengths = []
    p = len(org)
    head = struct.Struct("<6I")
    for _ in range(total - num):
        n, *vals = head.unpack_from(data, p)
        lengths.append(n)
        offsets.append(p + 4)
        y.append(vals)
        p += head.size + n
    assert p == len(data)
    y = np.asarray(y)
    t = 128 * y - prior
    targets = {
        "teacher": (t + 64) // 128,
        "blend": (128 * y + t + 128) // 256,
        "floor": np.maximum(y, (128 * y + t + 128) // 256),
        "band": np.clip((t + 64) // 128, y, (41 * y + 20) // 40),
    }
    for rule, labels in targets.items():
        legal = labels.clip(1, np.asarray(lengths)[:, None])
        print(rule, "clamped training targets", np.count_nonzero(labels != legal))
        changed = bytearray(data)
        for pos, row in zip(offsets, legal, strict=True):
            struct.pack_into("<5I", changed, pos, *row)
        put(fit.ROOT / rule / "input.bin", changed)


def info():
    return {
        "parent": digest(mix.PINS),
        "data": {key: digest(fit.ROOT / key / "input.bin") for key in RULES},
        "tables": {k: digest(fit.path(k)) for k in VARIANTS},
    }


def train(jobs):
    assemble()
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

    def one(rule):
        root = fit.ROOT / rule
        subprocess.run(
            [
                exe,
                root / "input.bin",
                fit.BASE,
                root,
                str(min(jobs, len(STRENGTHS))),
                *STRENGTHS,
            ],
            check=True,
        )
        assert (
            (root / "errors.bin")
            .read_bytes()
            .startswith(fit.path("errors").read_bytes())
        )
        print("finished", rule, flush=True)

    with ThreadPoolExecutor(max_workers=max(1, jobs // len(STRENGTHS))) as pool:
        list(pool.map(one, RULES))
    pin(PINS, info())


def check():
    mix.check()
    assert inputs.read(PINS) == info()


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
        screen.screen(args.jobs, ("original", *VARIANTS), "prior")
