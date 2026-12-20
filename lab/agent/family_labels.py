"""Independently recount the frozen calibration input for all 19 profiles."""

import argparse
import json
import os
import struct
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import adapt_worker
import natural_fit
import numpy as np
from adapt_inputs import read
from build import PIN, digest, put, verify_export
from cache_lab import csv_out
from labels import EXACT, model, oracle
from residual_cases import pin
from traces import HERE, REPORT, ROOT
from truth import MODELS, ROUTES, route

PLAN = HERE / "FAMILIES.md"
DESIGN = natural_fit.ROOT / "design.bin"
BASE = ROOT / "families"
OUTPUT = REPORT / "families"
PINS = HERE / "family_labels.json"
SIZE = 130706
HEADER = struct.Struct("<6I")
BATCH = 16384


def rows():
    with DESIGN.open("rb") as src:
        assert int.from_bytes(src.read(4), "little") == SIZE
        for _ in range(SIZE):
            n, *previous = HEADER.unpack(src.read(HEADER.size))
            b = src.read(n)
            assert len(b) == n and 128 <= n <= 65536
            yield b.decode(), previous
        assert not src.read(1)


def target(i):
    return BASE / f"counts-{i}.bin"


def counts(i):
    a = np.fromfile(target(i), dtype="<u4")
    assert a.shape == (SIZE,) and a.min() > 0 and a.max() <= 65536
    return a


def meta():
    return {
        "plan": digest(PLAN),
        "five": digest(natural_fit.PINS),
        "data": digest(DESIGN),
        "encoders": digest(ROUTES),
        "profiles": {str(i): digest(target(i)) for i in EXACT},
        "qwen35_control": digest(BASE / "qwen35-control.bin"),
        "reference": PIN,
        "rows": SIZE,
    }


def label(i):
    count = oracle(i)
    y = np.fromiter((count(t) for t, _ in rows()), dtype="<u4", count=SIZE)
    put(target(i), y.tobytes())
    print("recounted", model(i), len(y), flush=True)


def parallel(jobs):
    natural_fit.check()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(label, EXACT))
    verify_prior()


def verify_prior():
    five = np.column_stack([counts(i) for i in MODELS])
    previous = np.array([v for _, v in rows()])
    diff = np.nonzero((five != previous).any(axis=1))[0]
    if len(diff):
        print("Prior count differences", len(diff), "first rows", diff[:8], flush=True)
        np.testing.assert_array_equal(five, previous)
    print(five.size, "previous training counts verified", flush=True)


def batch_file(j):
    return BASE / f"calibration-{j}.json"


def stage():
    a = []
    for j, (s, _) in enumerate(rows(), 1):
        a.append([[s[:1], s[1:]], 0])
        if len(a) == BATCH or j == SIZE:
            put(
                batch_file((j - 1) // BATCH),
                json.dumps(a, ensure_ascii=False, separators=(",", ":")).encode(),
            )
            a = []


def qwen35_control():
    """Independently apply the pinned counter's extra tokenizer_config markers."""
    from tokenizers import Tokenizer

    kind, path = route(10)
    assert kind == "tokenizer.json"
    enc = Tokenizer.from_file(str(path))
    enc.no_truncation()
    enc.no_padding()
    markers = [
        "<|audio_start|>",
        "<|audio_end|>",
        "<tts_pad>",
        "<tts_text_bos>",
        "<tts_text_eod>",
        "<tts_text_bos_single>",
        "<|audio_pad|>",
    ]
    assert enc.add_special_tokens(markers) == len(markers)
    y = counts(10)
    for j, (text, _) in enumerate(rows()):
        if any(marker in text for marker in markers):
            y[j] = len(enc.encode(text, add_special_tokens=False))
    put(BASE / "qwen35-control.bin", y.tobytes())
    return y


def control(i):
    y = counts(i)
    comparison = qwen35_control() if i == 10 else y
    print("raw configuration differences", i, int((y != comparison).sum()), flush=True)
    for j, l in enumerate(range(0, SIZE, BATCH)):
        actual = comparison[l : l + BATCH]
        with adapt_worker.worker(i, "regular", batch_file(j)) as (_, n, cmd):
            assert n == len(actual) and cmd("whole", 1) > 0
            np.testing.assert_array_equal(
                actual, cmd("values", 0)[:n], err_msg=f"{i}/{j}"
            )
    print("agreed", model(i), len(y), flush=True)


def controls(jobs):
    stage()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(control, EXACT))
    pin(PINS, meta())


def check():
    assert digest(DESIGN) == read(natural_fit.PINS)["data"]
    assert meta() == read(PINS)
    verify_prior()
    delta = np.fromfile(BASE / "qwen35-control.bin", dtype="<u4").astype("i8") - counts(
        10
    )
    info = [
        {
            "profile": i,
            "model": model(i),
            "examples": SIZE,
            "tokens": int(counts(i).sum()),
            "configuration_differences": int((delta != 0).sum()) if i == 10 else 0,
            "max_difference": int(abs(delta).max()) if i == 10 else 0,
            "matched_config_differences": 0,
            "previous": int(i in MODELS),
            "counts": digest(target(i)),
        }
        for i in EXACT
    ]
    csv_out("training.csv", info, OUTPUT)
    print(len(info) * SIZE, "training counts checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "controls", "check"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and specify a positive number of jobs")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    assert len(EXACT) == 19 and digest(DESIGN) == read(natural_fit.PINS)["data"]
    verify_export()
    adapt_worker.check()
    if args.op == "label":
        parallel(args.jobs)
    else:
        if args.op == "controls":
            controls(args.jobs)
        check()
