"""Independent sequences for the two frozen final-shard replays."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import adapt_budget as budget
import adapt_inputs as inputs
import truth
from build import digest
from cache_lab import json_out
from residual_cases import pin
from traces import HERE, ISSUES, TIMED
from truth import MODELS

PLAN = HERE / "ADAPT.md"


def root(n):
    return inputs.OUT / str(n)


def cases(n, i, timed=False):
    return root(n) / f"{'timed' if timed else 'all'}-{i}.json"


def reference(n, i):
    return root(n) / f"reference-{i}.json"


def file(n):
    return HERE / f"adapt_truth{n}.json"


def metadata(n, i):
    truth.verify(i)
    return {
        "selection": digest(PLAN),
        "encoders": digest(HERE / "truth.json"),
        "packs": digest(budget.SELECTED),
        "corpus": digest(inputs.MANIFEST),
        "steps": n,
        "profile": i,
        "reference": digest(reference(n, i)),
        "all": digest(cases(n, i)),
        "timed": digest(cases(n, i, True)),
    }


def verify(n, i):
    assert inputs.read(file(n))[str(i)] == metadata(n, i)
    data = inputs.read(reference(n, i))
    assert len(data) == ISSUES and all(len(row) == n + 1 for row in data)
    return data


def label(n, jobs, before=None):
    assert inputs.read(budget.SELECTED) == budget.metadata()
    data = inputs.episodes(n)
    for i in MODELS:
        truth.verify(i)
        labels = []
        if jobs == 1 and before is None:
            labels = truth.sequences(i, data, 1)
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                for j in range(0, len(data), jobs):
                    if before:
                        before()
                    labels.extend(
                        pool.map(partial(truth.sequence, i), data[j : j + jobs])
                    )
                    print("verified batch", n, i, len(labels), flush=True)
        assert len(labels) == ISSUES and all(len(row) == n + 1 for row in labels)
        json_out(reference(n, i), labels)
        rows = [[parts, seq[0][0]] for parts, seq in zip(data, labels, strict=True)]
        json_out(cases(n, i), rows)
        json_out(cases(n, i, True), rows[:TIMED])
        print("verified reference counts", n, i, len(rows) * (n + 1), flush=True)
    pin(file(n), {str(i): metadata(n, i) for i in MODELS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--steps", type=int, choices=inputs.HORIZONS)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for n in (args.steps,) if args.steps else inputs.HORIZONS:
        label(n, args.jobs)
