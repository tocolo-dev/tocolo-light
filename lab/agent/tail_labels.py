"""Get raw reference counts, keeping new test labels unavailable until selection."""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import adapt_worker
import family_eval
import numpy as np
import tail_inputs as src
from adapt_inputs import read
from build import PIN, digest, put, verify_export
from cache_lab import json_out
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, ISSUES, STEPS
from truth import ROUTES

TRAIN = HERE / "tail_labels.json"
TEST = HERE / "tail_references.json"
CHOICE = HERE / "tail_choice.json"
GROUPS = (*src.GROUPS, *src.FORMATS)


def folder(name):
    return src.BASE / name


def path(name, i):
    return folder(name) / f"reference-{i}.bin"


def inputs(name):
    return folder(name) / "input.json"


def source(name):
    return src.training() if name == "train" else src.data(name)


def pack(name):
    texts = source(name)
    if name not in src.FORMATS:
        json_out(inputs(name), [[[s[:1], s[1:]], 0] for s in texts])
    return len(texts)


@lru_cache(maxsize=1)
def split(name):
    return source(name)


@lru_cache(maxsize=1)
def counter(i):
    return oracle(i)


def batch(job):
    name, i, lo, hi = job
    count = counter(i)
    data = split(name)[lo:hi]
    if name in src.FORMATS:
        return [[count(t) for t in itertools.accumulate(row)] for row in data]
    return [count(t) for t in data]


def label(name, jobs):
    n = pack(name)
    block = 8 if name in src.FORMATS else n
    work = [(name, i, l, min(l + block, n)) for i in EXACT for l in range(0, n, block)]
    rows = {i: [] for i in EXACT}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (_, i, lo, hi), result in zip(work, pool.map(batch, work), strict=True):
            assert len(rows[i]) == lo and len(result) == hi - lo
            rows[i].extend(result)
            if hi == n and name in src.FORMATS:
                print(name, "labeled", i, flush=True)
    for i, r in rows.items():
        y = np.asarray(r, dtype="<u4")
        assert len(y) == n and y.min() > 0
        if name in src.FORMATS:
            assert (np.diff(y.astype("i8")) > 0).all()
        else:
            v = family_eval.call(i, "regular", inputs(name), False)
            np.testing.assert_array_equal(v, y, err_msg=f"{name}/{i}")
        put(path(name, i), y.tobytes())
    boundaries = STEPS + 1 if name in src.FORMATS else 1
    print("labeled", name, n * len(EXACT) * boundaries, "counts", flush=True)


def meta(train):
    names = ("train",) if train else GROUPS
    return {
        "sources": digest(src.TRAIN if train else src.TEST),
        "choice": None if train else digest(CHOICE),
        "encoders": digest(ROUTES),
        "reference": PIN,
        "worker": digest(adapt_worker.EXE),
        "counts": {
            name: {str(i): digest(path(name, i)) for i in EXACT} for name in names
        },
        "inputs": {
            name: digest(inputs(name)) for name in names if name not in src.FORMATS
        },
    }


def targets(name, i):
    a = np.fromfile(path(name, i), dtype="<u4").astype("i8")
    if name in src.FORMATS:
        a = a.reshape(ISSUES, STEPS + 1)
        assert (np.diff(a) > 0).all()
    assert a.min() > 0
    return a


def check(train):
    assert read(TRAIN if train else TEST) == meta(train)
    for name in ("train",) if train else GROUPS:
        a = source(name)
        if name not in src.FORMATS:
            assert read(inputs(name)) == [[[s[:1], s[1:]], 0] for s in a]
        for i in EXACT:
            assert len(targets(name, i)) == len(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "check"))
    p.add_argument("--test", action="store_true")
    p.add_argument("--key", choices=GROUPS)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    verify_export()
    adapt_worker.check()
    names = ("train",)
    if args.test:
        assert read(CHOICE)["reservation"] == digest(src.TEST)
        names = GROUPS
    if args.op == "label":
        for k in (args.key,) if args.key else names:
            assert k in names
            label(k, args.jobs)
        if not all(path(k, i).exists() for i in EXACT for k in names):
            print("Label the remaining test groups to continue")
            raise SystemExit
        pin(TEST if args.test else TRAIN, meta(not args.test))
    check(not args.test)
