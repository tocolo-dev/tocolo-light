"""Lock the independent labels for the extra profiles on previously used texts."""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import anchor_cases as short
import anchor_truth
import family_labels as training
import numpy as np
import prospect_cases as cases
from adapt_inputs import read
from build import digest
from cache_lab import json_out
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE
from truth import MODELS, ROUTES

BASE = training.BASE / "test"
PINS = HERE / "family_references.json"
AGENT = (*cases.FORMATS, "short_records", "short_plain")
SUITES = (*AGENT, *cases.SUITES)
EXTRA = tuple(i for i in EXACT if i not in MODELS)


def path(k, i):
    return BASE / k / f"reference-{i}.json"


def labels(k, i):
    return np.array(read(path(k, i)), dtype="i8")


def raw(k):
    return short.episodes(k[6:]) if k.startswith("short_") else cases.episodes(k)


def count(i, keys):
    encode = oracle(i)
    for k in keys:
        if k in AGENT:
            if k.startswith("short_"):
                a = anchor_truth.reference(k[6:])[i]
            else:
                episodes = raw(k)
                a = np.array(
                    [[encode(t) for t in itertools.accumulate(row)] for row in episodes]
                )
            assert (np.diff(a) > 0).all()
        else:
            path_in = cases.ROOT / k / "cases.json"
            a = np.array([encode("".join(parts)) for parts, _ in read(path_in)])
            assert a.min() > 0
        json_out(path(k, i), a.tolist())
    print("labeled", i, "on", len(keys), "groups", flush=True)


def verify(k):
    y = {i: labels(k, i) for i in EXACT}
    if k in AGENT:
        expected = (93, 5) if k.startswith("short_") else (128, 9)
        raw(k)
        assert all(
            a.shape == expected and a.min() > 0 and (np.diff(a) > 0).all()
            for a in y.values()
        )
        if k.startswith("short_"):
            earlier = anchor_truth.reference(k[6:])
            for i in EXACT:
                np.testing.assert_array_equal(y[i], earlier[i])
        else:
            prior = read(HERE / f"prospect_{k}.json")
            for i in MODELS:
                f = cases.ROOT / k / f"reference-{i}.json"
                assert prior[str(i)]["reference"] == digest(f)
                np.testing.assert_array_equal(
                    y[i], [[v[0] for v in row] for row in read(f)]
                )
    else:
        n = len(cases.documents(k))
        keep = read(cases.ROOT / k / "kept.json")
        assert len(keep) == n
        archive = cases.BASE / k / "labels.tsv"
        assert digest(archive) == cases.meta()["suites"][k]["source"]["labels.tsv"]
        old = np.loadtxt(archive, usecols=EXACT, dtype="i8")[keep, :]
        np.testing.assert_array_equal(
            np.column_stack([y[i] for i in EXACT]), old, err_msg=k
        )
    print("verified", k, sum(a.size for a in y.values()), flush=True)
    return y


def meta():
    return {
        "selection": digest(training.PLAN),
        "encoders": digest(ROUTES),
        "earlier": digest(cases.META),
        "shorter": digest(anchor_truth.PINS),
        "labels": {k: {str(i): digest(path(k, i)) for i in EXACT} for k in SUITES},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "check"))
    p.add_argument("--part", choices=("long", "other", "all"), default="all")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and give a positive job count")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    assert len(EXTRA) == 14
    keys = {"long": cases.FORMATS, "other": SUITES[2:], "all": SUITES}[args.part]
    if args.op == "label":
        for k in keys:
            if k in AGENT:
                raw(k)
            else:
                cases.documents(k)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(partial(count, keys=keys), EXACT))
    for k in keys:
        verify(k)
    if args.op == "label" and all(path(k, i).is_file() for k in SUITES for i in EXACT):
        for k in SUITES:
            if k not in keys:
                verify(k)
        pin(PINS, meta())
    if args.op == "check":
        assert read(PINS) == meta()
