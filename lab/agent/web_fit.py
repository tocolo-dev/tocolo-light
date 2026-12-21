"""Training-only additions to the two fixed tables. See WEB_FIT.md."""

import argparse
import json
import os
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor

import compare
import family_fit
import family_labels
import numpy as np
import pair_check
import recheck_cases
import smith_cases
import tail_fit
import tail_inputs
import tail_labels
from adapt_inputs import fingerprint, read
from build import digest, put, verify_export
from cache_lab import HERE as CACHE
from labels import DATA, EXACT, oracle
from residual_cases import pin
from traces import HERE, ROOT
from truth import ROUTES

WORK = ROOT / "web_fit"
FILES = recheck_cases.BASE
SOURCE = FILES / "du-train.parquet"
URL = "https://huggingface.co/datasets/PaddlePaddle/dureader_robust/resolve/f502073a58309128b7c58c863232dc0b1f521b7d/plain_text/train/0000.parquet"
SHA = "3652ab044d02a2aa3a769e8907b54a412be6f0fc0d691c6c9463f1dc245a39d9"
PLAN = HERE / "WEB_FIT.md"
INPUTS = HERE / "web_fit_inputs.json"
GOLD = HERE / "web_labels.json"
PINS = HERE / "web_fits.json"
CODE = WORK / "fit.rs"
EXE = WORK / "fit"
KEYS = ("web000", "web400", "web110", "web410", "web440", "web111", "web414", "web444")


def exclude():
    seen = tail_inputs.excluded()
    seen.update(map(fingerprint, tail_inputs.training()))
    for name in tail_inputs.GROUPS:
        seen.update(map(fingerprint, tail_inputs.data(name)))
    for f in recheck_cases.FORMATS:
        for rows in (tail_inputs.data(f), smith_cases.episodes(f)):
            for e in rows:
                seen.update(fingerprint(s) for s in (*e, "".join(e)))
        for p in (*recheck_cases.SPLITS, "coding"):
            for e in recheck_cases.episodes(p, f):
                seen.update(fingerprint(s) for s in (*e, "".join(e)))
    # Membership only. These inputs must never be training examples.
    base = DATA / "target/lab"
    for root in (base, base / "v2"):
        for p in root.glob("*/texts.jsonl"):
            with p.open("rb") as inp:
                for line in inp:
                    s = json.loads(line)
                    if isinstance(s, str):
                        seen.add(fingerprint(s))
    return seen


def design():
    import pyarrow.parquet as pq

    assert SOURCE.stat().st_size == 9044083 and digest(SOURCE) == SHA
    blocked = exclude()
    items = pq.read_table(SOURCE, columns=["context"], use_threads=False)[
        "context"
    ].to_pylist()
    assert len(items) == 14520
    candidates = {s for s in items if 512 < len(s.encode()) <= 65536}
    contexts = sorted(
        (s for s in candidates if fingerprint(s) not in blocked), key=fingerprint
    )
    blocked.update(map(fingerprint, contexts))
    groups = []
    for j in range(0, len(contexts) - 7, 8):
        text = "\n\n".join(contexts[j : j + 8])
        if len(text.encode()) <= 65536 and fingerprint(text) not in blocked:
            groups.append(text)
            blocked.add(fingerprint(text))
    assert contexts and groups
    put(WORK / "risk.bin", tail_inputs.DESIGN.read_bytes())
    for name, data in (("du", contexts), ("groups", groups)):
        buf = bytearray(struct.pack("<I", len(data)))
        for s in data:
            b = s.encode()
            buf += struct.pack("<I", len(b)) + b
        put(WORK / (name + ".bin"), bytes(buf))
    path = WORK / "texts.json"
    put(path, json.dumps(contexts + groups, ensure_ascii=False).encode())
    pin(
        INPUTS,
        {
            "source": URL,
            "sha": SHA,
            "plan": digest(PLAN),
            "previous": digest(tail_inputs.TRAIN),
            "reservation": digest(recheck_cases.META),
            "smith": digest(smith_cases.META),
            "unique": len(candidates),
            "eligible": len(contexts),
            "groups": len(groups),
            "counts": len(contexts) + len(groups),
            "text": digest(path),
            "design": {
                s: digest(WORK / (s + ".bin")) for s in ("risk", "du", "groups")
            },
        },
    )
    print(
        len(contexts),
        "contexts",
        len(groups),
        "groups",
        len(candidates) - len(contexts),
        "overlaps",
    )


def inputs():
    m = read(INPUTS)
    assert m["plan"] == digest(PLAN) and m["source"] == URL and m["sha"] == SHA
    assert m["previous"] == digest(tail_inputs.TRAIN) and m["reservation"] == digest(
        recheck_cases.META
    )
    assert m["smith"] == digest(smith_cases.META)
    assert m["text"] == digest(WORK / "texts.json")
    for key, h in m["design"].items():
        assert digest(WORK / (key + ".bin")) == h
    return m


def target(i):
    return WORK / "train" / f"reference-{i}.bin"


def label(i):
    src = WORK / "texts.json"
    count = oracle(i)
    y = np.array([count(s) for s in read(src)], dtype="<u4")
    assert y.min() > 0 and y.max() <= 65536
    np.testing.assert_array_equal(
        y, pair_check.values(compare.EXE, [src], i, "regular")
    )
    previous = tail_labels.path("train", i).read_bytes()
    put(target(i), previous + y.tobytes())
    print(i, "verified", len(y), flush=True)


def labels():
    return {
        "inputs": digest(INPUTS),
        "original": digest(tail_labels.TRAIN),
        "encoder": digest(ROUTES),
        "reference": digest(compare.EXE),
        "counts": {str(i): digest(target(i)) for i in EXACT},
    }


def source():
    return tail_fit.source().split("fn main() {")[0] + (HERE / "web_fit.rs").read_text()


def pack(key, i):
    assert key in KEYS
    return WORK / f"{key}-{i}.tlp"


def meta():
    assert CODE.read_text() == source()
    for i in EXACT:
        for key in KEYS:
            b = pack(key, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
        for k, v in (("web000", "w0-b1"), ("web400", "w4-b1")):
            assert pack(k, i).read_bytes() == tail_fit.pack(v, i).read_bytes()
    return {
        "source": digest(CODE),
        "training": digest(GOLD),
        "original": digest(tail_fit.PINS),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def main(op, jobs):
    if op == "prepare":
        design()
    m = inputs()
    if op == "prepare":
        verify_export()
        assert digest(compare.CRATE / "src/main.rs") == digest(CACHE / "compare.rs")
        os.environ.update(RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        tail_labels.check(True)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(label, EXACT))
        pin(GOLD, labels())
    assert read(GOLD) == labels()
    n = m["counts"] + sum(read(tail_inputs.TRAIN)["counts"].values())
    assert all(target(i).stat().st_size == 4 * n for i in EXACT)
    if op == "prepare":
        return
    tail_fit.check()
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
                tail_inputs.BASE,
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
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(a.op, a.jobs)
