"""Try longer multilingual examples drawn solely from the original training splits."""

import argparse
import json
import os
import struct
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import adapt_fit as fit
import adapt_inputs as inputs
import adapt_labels
import adapt_mix as mix
import adapt_prior
import center_fit
import numpy as np
import truth
from build import digest, put
from cache_lab import TRAIN, json_out
from labels import DATA
from residual_cases import pin
from traces import HERE

ROOT = inputs.OUT / "languages"
PARTS = ("sentences6", "wiki7")
META = HERE / "language_inputs.json"
LABELS = HERE / "language_labels.json"
FROZEN = HERE / "language_fits.json"
# Keep both original general targets for comparison. The added paragraphs
# always use the actual count of the concatenation, including separators.
RECIPES = {"exact": mix.ROOT, "guard": fit.ROOT / "floor"}
RULES = ("all-0.25", "all-1", "all-4", "all-16", "all-64", "hash-1", "hash-4", "pair-1")
VARIANTS = tuple(f"{tag}-{k}" for tag in RECIPES for k in RULES)


def paragraphs(texts):
    batch = []
    size = 0
    for text in texts:
        batch.append(text)
        size += len(text.encode()) + 1
        if size >= 1536:
            yield "\n".join(batch)
            batch = []
            size = 0
    if size >= 513:
        yield "\n".join(batch)


def create():
    hashes = inputs.read(TRAIN / "inputs.json")
    for k in ("targets.npz", "windows.npy"):
        assert digest(TRAIN / k) == hashes[k]
    raw = np.load(TRAIN / "windows.npy", mmap_mode="r")
    with np.load(TRAIN / "targets.npz") as data:
        n, ptr = data["lengths"], data["ptr"]
    files = {}
    groups = defaultdict(list)
    j = 0
    for section in center_fit.PARTS:
        root = DATA / "target/lab/v2" / section
        with (root / "texts.jsonl").open("rb") as fp:
            if section not in PARTS:
                j += sum(1 for _ in fp)
                continue
            codes = inputs.read(root / "groups.json")
            files[section] = {
                k: digest(root / k) for k in ("texts.jsonl", "groups.json")
            }
            for line, (source, kind, language) in zip(fp, codes, strict=True):
                assert source == section
                text = json.loads(line)
                w = raw[ptr[j] : ptr[j + 1]]
                assert text.encode() == (w >> 16).astype("<u2").tobytes()[: n[j]]
                groups[section, language].append(text)
                j += 1
    assert j == len(n)
    data, locations = [], []
    for key, texts in sorted(groups.items()):
        for para in paragraphs(texts):
            data.append(para)
            locations.append(key)
    json_out(ROOT / "joined.json", data)
    json_out(ROOT / "keys.json", locations)
    info = {
        "inputs": files,
        "rows": sum(map(len, groups.values())),
        "groups": len(groups),
        "documents": len(data),
        "bytes": sum(len(t.encode()) for t in data),
        "text": digest(ROOT / "joined.json"),
        "keys": digest(ROOT / "keys.json"),
    }
    pin(META, info)
    print(
        info["rows"],
        "training snippets",
        info["groups"],
        "groups",
        info["documents"],
        "joined",
        info["bytes"],
        "bytes",
    )


def joined():
    info = inputs.read(META)
    assert digest(ROOT / "joined.json") == info["text"]
    assert digest(ROOT / "keys.json") == info["keys"]
    return inputs.read(ROOT / "joined.json")


def targets():
    return {
        "data": digest(META),
        "encoders": digest(HERE / "truth.json"),
        "counts": {str(i): digest(ROOT / f"y-{i}.json") for i in truth.MODELS},
    }


def label(jobs):
    data = joined()
    size = max(16, len(data) // (jobs * 8))
    blocks = [data[i : i + size] for i in range(0, len(data), size)]
    for i in truth.MODELS:
        truth.verify(i)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            values = [
                x for b in pool.map(partial(adapt_labels.count, i), blocks) for x in b
            ]
        assert len(values) == len(data) and min(values) > 0
        json_out(ROOT / f"y-{i}.json", values)
        print("labeled", i, len(values), flush=True)
    pin(LABELS, targets())


def pin_info():
    return {
        "input": digest(LABELS),
        "mixed": digest(mix.PINS),
        "agent": digest(fit.PINS),
        "regularizer": digest(adapt_prior.PINS),
        "features": {name: digest(ROOT / name / "design.bin") for name in RECIPES},
        "candidates": {k: digest(raw(k)) for k in VARIANTS},
    }


def raw(k):
    name, rule = k.split("-", 1)
    assert k in VARIANTS
    return ROOT / name / (rule + ".bin")


def table(k, i):
    data = np.fromfile(
        raw(k), dtype="u1", count=131072, offset=truth.MODELS.index(i) * 131072
    )
    assert len(data) == 131072
    return data.tobytes()


def train(jobs):
    adapt_prior.check()
    assert targets() == inputs.read(LABELS)
    data = joined()
    y = np.column_stack([inputs.read(ROOT / f"y-{i}.json") for i in truth.MODELS])
    extra = bytearray()
    for text, row in zip(data, y, strict=True):
        b = text.encode()
        extra.extend(struct.pack("<6I", len(b), *row))
        extra.extend(b)
    exe = ROOT / "solve"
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

    def solve(key):
        folder = ROOT / key
        previous = RECIPES[key]
        original = bytearray((previous / "input.bin").read_bytes())
        rows = struct.unpack_from("<I", original)[0]
        struct.pack_into("<I", original, 0, rows + len(data))
        original.extend(extra)
        path = folder / "design.bin"
        put(path, original)
        subprocess.run(
            [exe, path, fit.BASE, folder, str(min(jobs, len(RULES))), *RULES],
            check=True,
        )
        assert (
            (folder / "errors.bin")
            .read_bytes()
            .startswith((previous / "errors.bin").read_bytes())
        )

    with ThreadPoolExecutor(max_workers=max(1, jobs // len(RULES))) as pool:
        list(pool.map(solve, RECIPES))
    pin(FROZEN, pin_info())


def check():
    adapt_prior.check()
    assert inputs.read(LABELS) == targets()
    assert inputs.read(FROZEN) == pin_info()
    for i in truth.MODELS:
        old = fit.table("original", i)
        for k in VARIANTS:
            b = np.frombuffer(table(k, i), "u1")
            coeff = np.r_[b[:65536].astype("i2") - 64, b[65536:].view("i1")]
            assert abs(coeff - old).max() <= 16


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "label", "fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.op == "build":
        create()
    elif args.op == "label":
        label(args.jobs)
    elif args.op == "fit":
        train(args.jobs)
        check()
    else:
        check()
