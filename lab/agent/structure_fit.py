"""Calibrate repeated separators and escaped lines with generated training text."""

import argparse
import itertools
import json
import os
import string
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor

import compare
import family_fit
import family_labels
import nonascii_cases
import numpy as np
import pair_check
import recheck_cases
import tail_fit
import web_fit
from adapt_inputs import fingerprint, read
from build import digest, put, verify_export
from cache_lab import HERE as CACHE
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, ROOT
from truth import ROUTES

WORK = ROOT / "structure"
PLAN = HERE / "STRUCTURE.md"
INPUTS = HERE / "structure_inputs.json"
GOLD = HERE / "structure_labels.json"
PINS = HERE / "structure_fits.json"
CODE = WORK / "fit.rs"
EXE = WORK / "fit"
KEYS = tuple("tiles" + str(i) for i in (0, 1, 4, 16, 64, 256))
TEXT = WORK / "tiles.json"
BINARY = WORK / "tiles.bin"


def generate():
    sizes = (*range(1, 9), 12, 16, 24, 32)
    padding = (("", ""), (" ", ""), (" ", " "))
    for c, n, (left, right), ending in itertools.product(
        string.punctuation, sizes, padding, ("\n", "\r\n")
    ):
        tile = left + c * n + right + ending
        for _ in range(3):
            yield tile * ((1024 + len(tile) - 1) // len(tile))
            tile = json.dumps(tile)[1:-1]


def identity():
    return {
        "plan": digest(PLAN),
        "previous": digest(web_fit.INPUTS),
        "reserved": digest(nonascii_cases.META),
        "texts": digest(TEXT),
        "binary": digest(BINARY),
    }


def design():
    web_fit.inputs()
    blocked = web_fit.exclude()
    blocked.update(map(fingerprint, read(web_fit.WORK / "texts.json")))
    for f in recheck_cases.FORMATS:
        for row in nonascii_cases.episodes(f):
            blocked.update(fingerprint(s) for s in (*row, "".join(row)))
    candidates = set(generate())
    texts = sorted(
        (s for s in candidates if fingerprint(s) not in blocked), key=fingerprint
    )
    assert all(s.isascii() and 1024 <= len(s) < 1200 for s in texts)
    buf = bytearray(struct.pack("<I", len(texts)))
    for s in texts:
        buf += struct.pack("<I", len(s)) + s.encode()
    put(BINARY, bytes(buf))
    put(TEXT, json.dumps(texts).encode())
    pin(INPUTS, dict(identity(), unique=len(candidates), counts=len(texts)))
    print(
        len(texts),
        "training rows",
        len(candidates) - len(texts),
        "overlaps",
        flush=True,
    )


def target(i):
    return WORK / "train" / f"reference-{i}.bin"


def label(i):
    count = oracle(i)
    y = np.array([count(s) for s in read(TEXT)], dtype="<u4")
    assert y.min() > 0 and y.max() <= 65536
    np.testing.assert_array_equal(
        y, pair_check.values(compare.EXE, [TEXT], i, "regular")
    )
    put(target(i), web_fit.target(i).read_bytes() + y.tobytes())
    print(i, "verified", len(y), flush=True)


def labels():
    return {
        "inputs": digest(INPUTS),
        "previous": digest(web_fit.GOLD),
        "encoder": digest(ROUTES),
        "reference": digest(compare.EXE),
        "counts": {str(i): digest(target(i)) for i in EXACT},
    }


def source():
    return (
        tail_fit.source().split("fn main() {")[0]
        + (HERE / "structure_fit.rs").read_text()
    )


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def meta():
    assert CODE.read_text() == source()
    for i in EXACT:
        assert pack(KEYS[0], i).read_bytes() == web_fit.pack("web444", i).read_bytes()
        for k in KEYS:
            b = pack(k, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
    return {
        "source": digest(CODE),
        "training": digest(GOLD),
        "original": digest(web_fit.PINS),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def main(op, jobs):
    if op == "prepare":
        design()
    m = read(INPUTS)
    assert all(m[k] == v for k, v in identity().items())
    assert read(web_fit.GOLD) == web_fit.labels()
    if op == "prepare":
        verify_export()
        assert digest(compare.CRATE / "src/main.rs") == digest(CACHE / "compare.rs")
        assert digest(compare.CRATE / "Cargo.lock") == digest(CACHE / "Cargo.lock")
        os.environ.update(RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(label, EXACT))
        pin(GOLD, labels())
    assert read(GOLD) == labels()
    for i in EXACT:
        assert (
            target(i).stat().st_size
            == web_fit.target(i).stat().st_size + 4 * m["counts"]
        )
    if op == "prepare":
        return
    assert web_fit.meta() == read(web_fit.PINS)
    if op == "fit":
        put(CODE, source().encode())
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
        )
        subprocess.run(
            [
                EXE,
                family_labels.DESIGN,
                family_fit.BASE,
                WORK,
                web_fit.WORK,
                str(jobs),
                *map(str, EXACT),
            ],
            check=True,
        )
        pin(PINS, meta())
    assert read(PINS) == meta()
    print("verified", len(KEYS) * len(EXACT), "tables")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("prepare", "fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(args.op, args.jobs)
