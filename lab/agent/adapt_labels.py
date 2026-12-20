"""Count only disjoint calibration additions. No test labels are used for fitting."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import adapt_inputs as inputs
import numpy as np
import truth
from build import digest
from cache_lab import json_out
from residual_cases import pin
from traces import HERE

PINS = HERE / "adapt_labels.json"
ROOT = inputs.OUT / "calibration"


def count(i, data):
    encode = truth.reader(i)
    return [len(encode(s)) for s in data]


def path(i):
    return ROOT / f"labels-{i}.json"


def signature():
    return {
        "corpus": digest(inputs.MANIFEST),
        "encoders": digest(HERE / "truth.json"),
        "counts": {str(i): digest(path(i)) for i in truth.MODELS},
    }


def labels():
    assert signature() == inputs.read(PINS)
    y = np.column_stack([inputs.read(path(i)) for i in truth.MODELS])
    assert y.shape == (inputs.spec()["calibration"]["turns"], len(truth.MODELS))
    assert y.min() > 0
    return y


def write(jobs):
    data = inputs.training()
    # Interleave longer and shorter messages across the workers.
    n = max(32, len(data) // (jobs * 8))
    parts = [data[j : j + n] for j in range(0, len(data), n)]
    for i in truth.MODELS:
        truth.verify(i)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            values = [x for block in pool.map(partial(count, i), parts) for x in block]
        assert len(values) == len(data)
        json_out(path(i), values)
        print("verified training labels", i, len(values), sum(values), flush=True)
    pin(PINS, signature())
    labels()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    write(ap.parse_args().jobs)
