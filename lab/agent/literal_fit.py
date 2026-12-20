"""Fit the existing lookup loop to two representations and several loss functions."""

import argparse
import os
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import adapt_fit as original
import adapt_inputs as inputs
import adapt_labels
import language_cases as cases
import language_fit as language
import numpy as np
import truth
from build import digest, put
from cache_lab import json_out
from confirm_build import change
from residual_cases import pin
from traces import HERE
from truth import MODELS

ROOT = inputs.OUT / "literal"
MANIFEST = HERE / "literal_inputs.json"
TARGETS = HERE / "literal_labels.json"
PINS = HERE / "literal_fits.json"
PARENT = language.ROOT / "exact/design.bin"
DATA = ROOT / "input.bin"
SOLVER = ROOT / "solve"
RECIPES = ("base", "token", "relative", "short", "robust", "joined")
RULES = tuple(f"{recipe}-{penalty}" for recipe in RECIPES for penalty in (1, 4, 16))


def create():
    raw = inputs.training()
    keys = inputs.read(inputs.OUT / "source.json")
    used = set(map(inputs.fingerprint, raw))
    where = []
    rows = []
    for j, s in enumerate(raw):
        plain = cases.plain(s)
        tag = inputs.fingerprint(plain)
        if tag in used or not 128 <= len(plain.encode()) <= 65536:
            continue
        used.add(tag)
        rows.append(plain)
        where.append(j)
    json_out(ROOT / "plain.json", rows)
    json_out(ROOT / "index.json", where)
    meta = {
        "original": digest(inputs.MANIFEST),
        "serializer": digest(HERE / "language_cases.py"),
        "plain": digest(ROOT / "plain.json"),
        "index": digest(ROOT / "index.json"),
        "issues": len({keys[j][0] for j in where}),
        "examples": len(rows),
        "bytes": sum(len(s.encode()) for s in rows),
    }
    pin(MANIFEST, meta)
    print(
        "additional rows",
        meta["examples"],
        "bytes",
        meta["bytes"],
        "issues",
        meta["issues"],
        flush=True,
    )


def training():
    info = inputs.read(MANIFEST)
    assert info["original"] == digest(inputs.MANIFEST)
    assert info["serializer"] == digest(HERE / "language_cases.py")
    assert info["plain"] == digest(ROOT / "plain.json") and info["index"] == digest(
        ROOT / "index.json"
    )
    return inputs.read(ROOT / "plain.json")


def labels():
    return {
        "data": digest(MANIFEST),
        "encoders": digest(HERE / "truth.json"),
        "counts": {str(i): digest(ROOT / f"y-{i}.json") for i in MODELS},
    }


def label(jobs):
    data = training()
    n = max(16, len(data) // (jobs * 8))
    blocks = [data[j : j + n] for j in range(0, len(data), n)]
    for i in MODELS:
        truth.verify(i)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            counts = [
                x
                for batch in pool.map(partial(adapt_labels.count, i), blocks)
                for x in batch
            ]
        assert len(counts) == len(data) and min(counts) > 0
        json_out(ROOT / f"y-{i}.json", counts)
        print("counted", i, len(counts), flush=True)
    pin(TARGETS, labels())


def solver():
    # Keep the fitted format and original optimizer frozen. Substitute a
    # per-row weight in all three uses, including the objective check.
    original.verify()
    src = (HERE / "adapt_fit.rs").read_text()
    before, rest = src.split("    fn fit(&self,")
    assert rest.count("self.scale") == 3
    src = before + "    fn fit(&self," + rest.replace("self.scale", "scale")
    src = change(
        src,
        "let mut r = errors.to_vec();",
        """let scale = self.weights(errors,mode);
        let mode = "all";
        let mut r = errors.to_vec();""",
    )
    src = change(src, 'assert!(["pair", "hash", "all"].contains(&mode));', "")
    return src + "\n" + (HERE / "literal_weight.rs").read_text()


def variant(k):
    assert k in RULES
    return ROOT / (k + ".bin")


def table(k, i):
    return ROOT / "tables" / f"{k}-{i}.tlp"


def info():
    return {
        "input": digest(DATA),
        "targets": digest(TARGETS),
        "parent": digest(language.FROZEN),
        "source": digest(ROOT / "solve.rs"),
        "errors": digest(ROOT / "errors.bin"),
        "calibration": {k: digest(variant(k)) for k in RULES},
        "tables": {k: {str(i): digest(table(k, i)) for i in MODELS} for k in RULES},
    }


def fit(jobs):
    language.check()
    assert inputs.read(TARGETS) == labels()
    data = training()
    y = np.column_stack([inputs.read(ROOT / f"y-{i}.json") for i in MODELS])
    content = bytearray(PARENT.read_bytes())
    n = struct.unpack_from("<I", content)[0]
    assert n == 14173 + 59373 + 17814
    struct.pack_into("<I", content, 0, n + len(data))
    for s, counts in zip(data, y, strict=True):
        b = s.encode()
        content.extend(struct.pack("<6I", len(b), *counts))
        content.extend(b)
    put(DATA, content)
    put(ROOT / "solve.rs", solver().encode())
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "-Dwarnings",
            ROOT / "solve.rs",
            "-o",
            SOLVER,
        ],
        check=True,
    )
    # The identical byte loss must reproduce a frozen prior pack before
    # any differences are attributed to the augmentation or the loss.
    proof = ROOT / "control"
    proof.mkdir(exist_ok=True)
    subprocess.run([SOLVER, PARENT, original.BASE, proof, "1", "base-4"], check=True)
    assert digest(proof / "base-4.bin") == digest(language.raw("exact-all-4"))
    print("control reproduced", flush=True)
    subprocess.run([SOLVER, DATA, original.BASE, ROOT, str(jobs), *RULES], check=True)
    for k in RULES:
        raw = variant(k).read_bytes()
        assert len(raw) == 131072 * len(MODELS)
        for j, i in enumerate(MODELS):
            put(
                table(k, i),
                original.original(i).read_bytes()[:8]
                + raw[j * 131072 : (j + 1) * 131072],
            )
    pin(PINS, info())


def check():
    language.check()
    assert inputs.read(TARGETS) == labels()
    assert inputs.read(PINS) == info()
    assert (ROOT / "solve.rs").read_text() == solver()
    assert (
        (ROOT / "errors.bin")
        .read_bytes()
        .startswith((PARENT.parent / "errors.bin").read_bytes())
    )
    for i in MODELS:
        prior = original.table("original", i)
        for k in RULES:
            raw = table(k, i).read_bytes()
            assert (
                len(raw) == 131080 and raw[:8] == original.original(i).read_bytes()[:8]
            )
            b = np.frombuffer(raw[8:], "u1")
            diff = np.r_[b[:65536].astype("i2") - 64, b[65536:].view("i1")] - prior
            assert diff.any() and abs(diff).max() <= 16


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "label", "fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.op == "build":
        create()
    elif args.op == "label":
        label(args.jobs)
    elif args.op == "fit":
        fit(args.jobs)
        check()
    else:
        check()
