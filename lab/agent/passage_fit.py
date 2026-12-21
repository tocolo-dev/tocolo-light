"""Run the training-only reading-passage ablations from PASSAGES.md."""

import argparse
import json
import os
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import quote

import compare
import family_fit
import family_labels
import nonascii_cases
import numpy as np
import pair_check
import recheck_cases
import structure_fit as tiles
import tail_fit
import web_fit
from adapt_inputs import fingerprint, read
from build import digest, put, verify_export
from cache_lab import HERE as CACHE
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, ROOT
from truth import ROUTES

WORK = ROOT / "passages"
PLAN = HERE / "PASSAGES.md"
INPUTS = HERE / "passage_inputs.json"
GOLD = HERE / "passage_labels.json"
PINS = HERE / "passage_fits.json"
CODE = WORK / "fit.rs"
EXE = WORK / "fit"
KEYS = tuple(
    f"t{w}p{s}" for w in (16, 256) for s in ("00", "10", "40", "01", "11", "44")
)
TEXT = WORK / "texts.json"
URL = "https://huggingface.co/datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text/train-00000-of-00001.parquet"
SOURCE = recheck_cases.BASE / "squad-train.parquet"
SHA = "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b"


def exclusions():
    blocked = web_fit.exclude()
    for path in (web_fit.WORK / "texts.json", tiles.TEXT):
        blocked.update(map(fingerprint, read(path)))
    for f in recheck_cases.FORMATS:
        for row in nonascii_cases.episodes(f):
            blocked.update(fingerprint(s) for s in (*row, "".join(row)))
    return blocked


def identity():
    return {
        "plan": digest(PLAN),
        "source": URL,
        "sha": SHA,
        "previous": digest(tiles.INPUTS),
        "texts": digest(TEXT),
        "design": {k: digest(WORK / (k + ".bin")) for k in ("context", "documents")},
    }


def design():
    import pyarrow.parquet as pq

    assert SOURCE.stat().st_size == 14458314 and digest(SOURCE) == SHA
    raw = pq.read_table(
        SOURCE, columns=["context", "title", "question"], use_threads=False
    )
    assert len(raw) == 87599
    candidates = {}
    for row in raw.to_pylist():
        s = row["context"]
        if 512 < len(s.encode()) <= 65536:
            candidates.setdefault(s, (row["title"], row["question"]))
    blocked = exclusions()
    contexts = []
    docs = []
    for text in sorted(candidates, key=fingerprint):
        title, question = candidates[text]
        url = "https://en.wikipedia.org/wiki/" + quote(title, safe="")
        passage = f"{question}\n\n[{title.replace('_', ' ')}]({url})\n{text}"
        escaped = json.dumps(passage, ensure_ascii=False)
        triplet = (text, passage, escaped)
        hashes = set(map(fingerprint, triplet))
        if hashes & blocked or len(hashes) != 3 or len(escaped.encode()) > 65536:
            continue
        blocked.update(hashes)
        contexts.append(text)
        docs.extend([passage, escaped])
    texts = contexts + docs
    assert len(texts) == 3 * len(contexts) > 0
    for name, rows in (("context", contexts), ("documents", docs)):
        buf = bytearray(struct.pack("<I", len(rows)))
        for s in rows:
            b = s.encode()
            buf += struct.pack("<I", len(b)) + b
        put(WORK / (name + ".bin"), bytes(buf))
    put(TEXT, json.dumps(texts, ensure_ascii=False).encode())
    pin(
        INPUTS,
        dict(
            identity(),
            candidates=len(candidates),
            eligible=len(contexts),
            counts=len(texts),
        ),
    )
    print(len(contexts), "contexts", len(docs), "documents", flush=True)


def target(i):
    return WORK / "train" / f"reference-{i}.bin"


def label(i):
    count = oracle(i)
    y = np.array([count(s) for s in read(TEXT)], dtype="<u4")
    assert y.min() > 0 and y.max() <= 65536
    np.testing.assert_array_equal(
        y, pair_check.values(compare.EXE, [TEXT], i, "regular")
    )
    put(target(i), tiles.target(i).read_bytes() + y.tobytes())
    print(i, "verified", len(y), flush=True)


def labels():
    return {
        "inputs": digest(INPUTS),
        "previous": digest(tiles.GOLD),
        "encoder": digest(ROUTES),
        "reference": digest(compare.EXE),
        "counts": {str(i): digest(target(i)) for i in EXACT},
    }


def source():
    return (
        tail_fit.source().split("fn main() {")[0]
        + (HERE / "passage_fit.rs").read_text()
    )


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def meta():
    assert CODE.read_text() == source()
    for i in EXACT:
        for w in (16, 256):
            assert (
                pack(f"t{w}p00", i).read_bytes()
                == tiles.pack(f"tiles{w}", i).read_bytes()
            )
        for k in KEYS:
            b = pack(k, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
    return {
        "source": digest(CODE),
        "training": digest(GOLD),
        "original": digest(tiles.PINS),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def main(op, jobs):
    if op == "prepare":
        design()
    m = read(INPUTS)
    assert all(m[k] == v for k, v in identity().items())
    assert all(read(tiles.INPUTS)[k] == v for k, v in tiles.identity().items())
    assert read(tiles.GOLD) == tiles.labels()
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
            target(i).stat().st_size == tiles.target(i).stat().st_size + 4 * m["counts"]
        )
    if op == "prepare":
        return
    assert tiles.meta() == read(tiles.PINS)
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
                tiles.WORK,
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
