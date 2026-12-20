"""Independent labels for both renderings of the reserved 16-update traces and four collections."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import adapt_labels
import language_cases as cases
import numpy as np
import truth
from adapt_inputs import read
from build import digest
from cache_lab import json_out
from language_cases import BASE, FORMATS, ROOT, STEPS, SUITES
from residual_cases import pin
from traces import HERE, ISSUES
from truth import MODELS

PLAN = HERE / "LANGUAGE.md"


def pins(key):
    return HERE / ("language_" + key + ".json")


def reference(key, i):
    return ROOT / key / f"reference-{i}.json"


def episode_file(key, i):
    return ROOT / key / f"all-{i}.json"


def meta(key, i):
    truth.verify(i)
    info = {
        "selection": digest(PLAN),
        "encoders": digest(HERE / "truth.json"),
        "corpus": digest(cases.META),
        "profile": i,
        "reference": digest(reference(key, i)),
    }
    if key in FORMATS:
        info.update(steps=STEPS, all=digest(episode_file(key, i)))
    return info


def verify(key, i):
    assert read(pins(key))[str(i)] == meta(key, i)
    data = read(reference(key, i))
    if key in FORMATS:
        assert len(data) == ISSUES and all(len(x) == STEPS + 1 for x in data)
    else:
        entry = cases.meta()["suites"][key]
        assert len(data) == entry["cases"] and min(data) > 0
        if key != "xquad":
            file = BASE / key / "labels.tsv"
            assert digest(file) == entry["source"]["labels.tsv"]
            keep = read(ROOT / key / "kept.json")
            earlier = np.loadtxt(file, usecols=(i,), dtype="i8")
            np.testing.assert_array_equal(data, earlier[keep], err_msg=f"{key}/{i}")
    return data


def label(key, jobs):
    if key in FORMATS:
        data = cases.episodes(key)
    else:
        data = cases.documents(key)
    info = {}
    for i in MODELS:
        truth.verify(i)
        if key in FORMATS:
            labels = truth.sequences(i, data, jobs)
            assert len(labels) == ISSUES and all(len(x) == STEPS + 1 for x in labels)
            pairs = [[d, r[0][0]] for d, r in zip(data, labels, strict=True)]
            json_out(episode_file(key, i), pairs)
        else:
            block = max(16, len(data) // (jobs * 8))
            batches = [data[n : n + block] for n in range(0, len(data), block)]
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                labels = [
                    x
                    for b in pool.map(partial(adapt_labels.count, i), batches)
                    for x in b
                ]
            assert len(labels) == len(data)
        json_out(reference(key, i), labels)
        info[str(i)] = meta(key, i)
        print("labeled", key, i, len(data), flush=True)
    # The two Qwen references agree throughout the coding replays.
    # This is a property of those texts. Check each language separately.
    if key in FORMATS:
        assert info["10"]["reference"] == info["11"]["reference"]
        assert len({m["reference"] for m in info.values()}) == 4
    else:
        refs = [read(reference(key, i)) for i in (10, 11)]
        differing = sum(a != b for a, b in zip(*refs, strict=True))
        assert len({m["reference"] for m in info.values()}) == 4 + int(differing > 0)
        print(key, "Qwen count differences", differing, flush=True)
    pin(pins(key), info)
    for i in MODELS:
        verify(key, i)
    print("checked", key, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key", choices=(*FORMATS, *SUITES))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in (args.key,) if args.key else (*FORMATS, *SUITES):
        label(key, args.jobs)
