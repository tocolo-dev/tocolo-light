"""Restore whole training paragraphs and group previously short calibration text."""

import argparse
import io
import json
import os
import struct
import subprocess
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

import adapt_domains as domains
import adapt_fit as original
import adapt_inputs as inputs
import adapt_labels
import adapt_worker as rust
import density
import language_cases as cases
import language_fit
import literal_fit as prior
import literal_screen as screen
import numpy as np
import truth
from build import digest, put
from cache_lab import TRAIN, json_out
from labels import DATA
from residual_cases import pin
from traces import HERE
from truth import MODELS

ROOT = prior.ROOT / "natural"
ARCHIVE = DATA / "target/experiments/panels/universal/wili-2018.zip"
HASH = "727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f"
MANIFEST = HERE / "natural_inputs.json"
TARGETS = HERE / "natural_labels.json"
PINS = HERE / "natural_fits.json"
RULES = tuple(
    f"{rule}-{p}"
    for rule in ("base", "token", "relative", "all3", "all4", "all5")
    for p in (1, 4, 16)
)
KEYS = ("previous", *RULES)
BASE = cases.BASE


def whole_wiki():
    root = BASE / "wiki7"
    info = inputs.read(language_fit.META)["inputs"]["wiki7"]
    assert all(digest(root / k) == v for k, v in info.items())
    with (root / "texts.jsonl").open("rb") as f:
        allowed = {
            (r[2], json.loads(line))
            for r, line in zip(inputs.read(root / "groups.json"), f, strict=True)
        }
    assert digest(ARCHIVE) == HASH
    with (
        zipfile.ZipFile(ARCHIVE) as arc,
        io.TextIOWrapper(arc.open("x_train.txt"), encoding="utf-8") as texts,
        io.TextIOWrapper(arc.open("y_train.txt"), encoding="utf-8") as langs,
    ):
        for text, lang in zip(texts, langs, strict=True):
            t = text.removesuffix("\n")
            code = lang.strip()
            b = t.encode()
            prefix = b[:240].decode("utf-8", "ignore")
            if (code, prefix) in allowed and 512 < len(b) <= 65536:
                yield code, t


def joined():
    info = inputs.read(TRAIN / "inputs.json")
    for name in ("windows.npy", "targets.npz"):
        assert digest(TRAIN / name) == info[name]
    raw = np.load(TRAIN / "windows.npy", mmap_mode="r")
    with np.load(TRAIN / "targets.npz") as meta:
        n, ptr = meta["lengths"], meta["ptr"]
    root = BASE / "fit"
    groups = defaultdict(list)
    with (root / "texts.jsonl").open("rb") as f:
        for j, (key, line) in enumerate(
            zip(inputs.read(root / "groups.json"), f, strict=True)
        ):
            if key not in ("sentence", "translated", "dialogue", "language"):
                continue
            b = (raw[ptr[j] : ptr[j + 1]] >> 16).astype("<u2").tobytes()[: n[j]]
            s = json.loads(line)
            assert s.encode() == b
            groups[key].append(s)
    for key, values in sorted(groups.items()):
        for s in language_fit.paragraphs(values):
            if len(s.encode()) <= 65536:
                yield key, s


def create():
    # Check for exact repeats. Only training portions of each source are eligible.
    prior.check()
    used = set(map(inputs.fingerprint, language_fit.joined()))
    for name in screen.OTHER:
        if name in cases.SUITES:
            path = cases.ROOT / name / "cases.json"
            assert digest(path) == cases.meta()["suites"][name]["hashes"]["cases.json"]
        else:
            path = domains.OUT / (name + ".json")
            assert digest(path) == inputs.read(domains.MANIFEST)["suites"][name]["text"]
        used.update(inputs.fingerprint("".join(row[0])) for row in inputs.read(path))
    fixed = used.copy()
    groups = defaultdict(list)
    for code, s in whole_wiki():
        groups[code].append(s)
    rows = []
    counts = Counter()

    def add(text, key):
        h = inputs.fingerprint(text)
        if h in used:
            return
        used.add(h)
        counts[key] += 1
        rows.append(text)

    for code, values in sorted(groups.items()):
        for s in sorted(values, key=inputs.fingerprint)[:96]:
            add(s, "wiki")
    for key, s in joined():
        add(s, key)
    assert not (fixed & set(map(inputs.fingerprint, rows)))
    json_out(ROOT / "texts.json", rows)
    meta = {
        "archive": HASH,
        "parent": digest(prior.PINS),
        "fit": {k: digest(BASE / "fit" / k) for k in ("texts.jsonl", "groups.json")},
        "groups": dict(counts),
        "languages": len(groups),
        "examples": len(rows),
        "bytes": sum(len(x.encode()) for x in rows),
        "texts": digest(ROOT / "texts.json"),
    }
    pin(MANIFEST, meta)
    print(
        len(rows),
        "inputs",
        meta["bytes"],
        "bytes",
        len(groups),
        "languages",
        dict(counts),
    )


def texts():
    meta = inputs.read(MANIFEST)
    assert digest(ROOT / "texts.json") == meta["texts"] and meta["parent"] == digest(
        prior.PINS
    )
    return inputs.read(ROOT / "texts.json")


def labels():
    return {
        "manifest": digest(MANIFEST),
        "encoders": digest(HERE / "truth.json"),
        "counts": {str(i): digest(ROOT / f"y-{i}.json") for i in MODELS},
    }


def label(jobs):
    data = texts()
    n = max(16, len(data) // (jobs * 8))
    blocks = [data[j : j + n] for j in range(0, len(data), n)]
    for i in MODELS:
        truth.verify(i)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            y = [
                x
                for block in pool.map(partial(adapt_labels.count, i), blocks)
                for x in block
            ]
        assert len(y) == len(data) and min(y) > 0
        json_out(ROOT / f"y-{i}.json", y)
        print("labeled", i, len(y), flush=True)
    pin(TARGETS, labels())
    controls(jobs)


def controls(jobs):
    rust.check()
    assert inputs.read(TARGETS) == labels()
    file = ROOT / "check.json"
    data = texts()
    json_out(file, [[[s[:1], s[1:]], 0] for s in data])

    def check_one(i):
        with rust.worker(i, "regular", file) as (_, n, cmd):
            assert n == len(data) and cmd("whole", 1) > 0
            np.testing.assert_array_equal(
                cmd("values", 0)[:n], inputs.read(ROOT / f"y-{i}.json")
            )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(check_one, MODELS))
    print(len(data) * len(MODELS), "training labels agree")


def table(k, i):
    if k == "previous":
        return prior.table("relative-4", i)
    assert k in RULES
    return ROOT / "tables" / f"{k}-{i}.tlp"


def info():
    return {
        "training": digest(TARGETS),
        "solver": digest(density.PINS),
        "data": digest(ROOT / "design.bin"),
        "tables": {k: {str(i): digest(table(k, i)) for i in MODELS} for k in RULES},
    }


def fit(jobs):
    density.check()
    assert labels() == inputs.read(TARGETS)
    data = texts()
    y = np.column_stack([inputs.read(ROOT / f"y-{i}.json") for i in MODELS])
    buf = bytearray(prior.DATA.read_bytes())
    n = struct.unpack_from("<I", buf)[0]
    struct.pack_into("<I", buf, 0, n + len(data))
    for text, counts in zip(data, y, strict=True):
        b = text.encode()
        buf.extend(struct.pack("<6I", len(b), *counts))
        buf.extend(b)
    put(ROOT / "design.bin", buf)
    subprocess.run(
        [density.SOLVER, ROOT / "design.bin", original.BASE, ROOT, str(jobs), *RULES],
        check=True,
    )
    for k in RULES:
        raw = (ROOT / f"{k}.bin").read_bytes()
        assert len(raw) == 131072 * 5
        for j, i in enumerate(MODELS):
            put(
                table(k, i),
                original.original(i).read_bytes()[:8]
                + raw[j * 131072 : (j + 1) * 131072],
            )
    pin(PINS, info())


def check():
    density.check()
    assert labels() == inputs.read(TARGETS) and inputs.read(PINS) == info()
    assert (
        (ROOT / "errors.bin")
        .read_bytes()
        .startswith((prior.ROOT / "errors.bin").read_bytes())
    )
    for k in RULES:
        for i in MODELS:
            raw = table(k, i).read_bytes()
            assert (
                len(raw) == 131080 and raw[:8] == original.original(i).read_bytes()[:8]
            )
            b = np.frombuffer(raw[8:], "u1")
            delta = np.r_[
                b[:65536].astype("i2") - 64, b[65536:].view("i1")
            ] - original.table("original", i)
            assert delta.any() and abs(delta).max() <= 16


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "op", choices=("build", "label", "fit", "screen", "check", "controls")
    )
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.op == "build":
        create()
    elif args.op == "label":
        label(args.jobs)
    elif args.op == "controls":
        controls(args.jobs)
    else:
        if args.op == "fit":
            fit(args.jobs)
        check()
        if args.op == "screen":
            screen.compare(args.jobs, KEYS, table, "natural")
            screen.summary(KEYS, "natural")
