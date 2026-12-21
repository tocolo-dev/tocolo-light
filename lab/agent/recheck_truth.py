"""Cross-check independent tokenizer counts and full Tocolo on long requests."""

import argparse
import json
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import compare
import nonascii_cases
import numpy as np
import pair_check
import recheck_cases as cases
import smith_cases
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import HERE as CACHE
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE
from truth import ROUTES

CHOICE = HERE / "recheck_choice.json"
BASE = cases.BASE / "truth"
PANELS = ("validation", "final", "coding", "smith", "transfer")
ADDITIONAL = {"smith": smith_cases, "transfer": nonascii_cases}


def folder(panel, f):
    return BASE / panel / f


def open_set(panel):
    assert panel in PANELS
    if panel != "validation":
        assert read(CHOICE)["split"] == digest(cases.META)
        assert read(CHOICE)["transfer"] == digest(smith_cases.META)
        assert read(CHOICE)["nonascii"] == digest(nonascii_cases.META)


def manifest(panel):
    return ADDITIONAL.get(panel, cases).META


def texts(panel, f):
    open_set(panel)
    data = folder(panel, f)
    with (data / "text.bin").open("rb") as src:
        while size := src.read(4):
            n = struct.unpack("<I", size)[0]
            text = src.read(n)
            assert len(text) == n
            yield text.decode()


def prepare(panel, f):
    rows = (
        ADDITIONAL[panel].episodes(f)
        if panel in ADDITIONAL
        else cases.episodes(panel, f)
    )
    data = folder(panel, f)
    data.mkdir(parents=True, exist_ok=True)
    with (data / "text.bin").open("wb") as out, (data / "text.json").open("wb") as js:
        js.write(b"[")
        for j, row in enumerate(rows):
            s = "".join(row)
            b = s.encode()
            out.write(struct.pack("<I", len(b)))
            out.write(b)
            if j:
                js.write(b",")
            js.write(json.dumps(s, ensure_ascii=False).encode())
        js.write(b"]")
    assert all(s == "".join(row) for row, s in zip(rows, texts(panel, f), strict=True))


@lru_cache(maxsize=1)
def counter(i):
    return oracle(i)


def label(job):
    panel, f, i = job
    data = folder(panel, f)
    count = counter(i)
    y = np.array([count(s) for s in texts(panel, f)], dtype="i8")
    assert y.min() > 0
    x = pair_check.values(compare.EXE, [data / "text.json"], i, "regular")
    np.testing.assert_array_equal(x, y, err_msg=f"{panel}/{f}/{i}")
    sampled = pair_check.values(compare.EXE, [data / "text.json"], i, "sampled")
    assert sampled.shape == y.shape and sampled.min() > 0
    pin(data / f"{i}.json", {"reference": y.tolist(), "sampled": sampled.tolist()})
    print("verified", panel, f, i, len(y), "counts", flush=True)


def population(panel):
    if panel in ADDITIONAL:
        return read(manifest(panel))["inputs"]["records"]["sizes"]["issues"]
    return read(cases.META)["splits"][panel]["records"]["sizes"]["issues"]


def counts(panel, f, method="reference"):
    open_set(panel)
    base = folder(panel, f)
    sources = read(BASE / panel / "reference.json")
    assert sources["inputs"] == digest(manifest(panel))
    assert sources["full"] == PIN
    assert sources["choice"] == (None if panel == "validation" else digest(CHOICE))
    all_rows = []
    for i in EXACT:
        name = base / f"{i}.json"
        assert digest(name) == sources["data"][f][name.name]
        all_rows.append(read(name)[method])
    y = np.array(all_rows, dtype="i8")
    assert y.shape == (len(EXACT), population(panel)) and y.min() > 0
    return y


def run(panel, jobs, report):
    open_set(panel)
    verify_export()
    assert digest(compare.CRATE / "src/main.rs") == digest(CACHE / "compare.rs")
    assert digest(compare.CRATE / "Cargo.lock") == digest(CACHE / "Cargo.lock")
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    if not report:
        for f in cases.FORMATS:
            prepare(panel, f)
        work = [(panel, f, i) for i in EXACT for f in cases.FORMATS]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(label, work))
    spec = {
        "inputs": digest(manifest(panel)),
        "full": PIN,
        "routes": digest(ROUTES),
        "worker": digest(compare.EXE),
        "choice": None if panel == "validation" else digest(CHOICE),
        "data": {
            f: {
                k: digest(folder(panel, f) / k)
                for k in ["text.bin", "text.json", *(f"{i}.json" for i in EXACT)]
            }
            for f in cases.FORMATS
        },
    }
    path = BASE / panel / "reference.json"
    if not report:
        pin(path, spec)
    assert read(path) == spec
    for f in cases.FORMATS:
        for name in ("reference", "sampled"):
            counts(panel, f, name)
    print(
        "verified", population(panel) * len(EXACT) * len(cases.FORMATS), panel, "counts"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "check"))
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    run(args.panel, args.jobs, args.op == "check")
