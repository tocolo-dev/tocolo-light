"""Growth errors after a measured prefix on the four prospective panels."""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import adapt_worker
import family_eval
import family_fit
import numpy as np
import recheck_cases
import recheck_truth as labels
import trial_source
from adapt_inputs import read
from build import digest
from cache_lab import PILOT, csv_out
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, REPORT, ROOT, STEPS

PLAN = HERE / "HEAD_TO_HEAD.md"
WORK = ROOT / "growth"
OUT = REPORT / "growth"
PANELS = labels.PANELS[1:]
N = 32


def messages(panel):
    labels.open_set(panel)
    inputs = []
    for f in recheck_cases.FORMATS:
        if panel in labels.ADDITIONAL:
            rows = labels.ADDITIONAL[panel].episodes(f)
        else:
            rows = recheck_cases.episodes(panel, f)
        inputs.append(rows[:N])
    result = [inputs[j % 2][j] for j in range(N)]
    assert all(len(v) == STEPS + 1 for v in result)
    return result


def file(panel, i):
    return WORK / panel / f"values-{i}.json"


@lru_cache(maxsize=1)
def counter(i):
    return oracle(i)


def evaluate(job):
    i, p = job
    directory = WORK / p
    rows = read(directory / "messages.json")
    encode = counter(i)
    y = np.array(
        [[encode(s) for s in itertools.accumulate(parts)] for parts in rows], dtype="i8"
    )
    saved = np.array(read(directory / "last.json")[str(i)])
    assert y.shape == (N, STEPS + 1) and y.min() > 0
    np.testing.assert_array_equal(y[:, -1], saved)
    path = directory / f"inputs-{i}.json"
    pin(path, [[row, int(t)] for row, t in zip(rows, y[:, 0], strict=True)])
    np.testing.assert_array_equal(family_eval.call(i, "regular", path, True), y)
    scores = {"reference": y.tolist()}
    for k, weights in (
        ("before", family_fit.pack(i)),
        ("chosen", trial_source.pack(i)),
    ):
        x = family_eval.call(i, "dual_roll", path, True, pack=weights)
        assert x.shape == y.shape
        np.testing.assert_array_equal(x[:, 0], y[:, 0])
        scores[k] = x.tolist()
    pin(file(p, i), scores)
    print(p, i, y.size, "verified", flush=True)


def signature():
    return {
        "plan": digest(PLAN),
        "choice": digest(labels.CHOICE),
        "worker": digest(adapt_worker.EXE),
        "inputs": {p: digest(WORK / p / "messages.json") for p in PANELS},
        "reference": {p: digest(labels.BASE / p / "reference.json") for p in PANELS},
        "answers": {p: {str(i): digest(file(p, i)) for i in PILOT} for p in PANELS},
    }


def run(jobs):
    trial_source.verify_tables()
    adapt_worker.check()
    os.environ.update(TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="1")
    for p in PANELS:
        v = messages(p)
        pin(WORK / p / "messages.json", v)
        a = np.stack([labels.counts(p, f) for f in recheck_cases.FORMATS])
        last = {
            str(i): [int(a[j % 2, list(EXACT).index(i), j]) for j in range(N)]
            for i in PILOT
        }
        pin(WORK / p / "last.json", last)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(evaluate, itertools.product(PILOT, PANELS)))
    pin(WORK / "checks.json", signature())


def stats(y, x):
    # A zero or negative delta is valid at a tokenizer boundary. Keep it
    # in the absolute token statistics and count its occurrence separately.
    d = (x - y).ravel()
    denom = abs(y).sum()
    assert denom > 0
    return {
        "n": d.size,
        "zero_or_negative": int((y <= 0).sum()),
        "reference_magnitude": int(denom),
        "absolute": int(abs(d).sum()),
        "signed": int(d.sum()),
        "wape": round(float(100 * abs(d).sum() / denom), 6),
        "p99_tokens": int(np.quantile(abs(d), 0.99, method="higher")),
        "worst_under": int(max(0, -d.min())),
        "worst_over": int(max(0, d.max())),
        "under512": int((d <= -512).sum()),
        "over512": int((d >= 512).sum()),
    }


def report():
    assert read(WORK / "checks.json") == signature()
    output = []
    for p in PANELS:
        data = [read(file(p, i)) for i in PILOT]
        y = np.stack([r["reference"] for r in data])
        for k in ("before", "chosen"):
            x = np.stack([r[k] for r in data])
            np.testing.assert_array_equal(x[:, :, 0], y[:, :, 0])
            for metric, ref, guess in (
                ("end", y[:, :, -1], x[:, :, -1]),
                ("net", y[:, :, -1] - y[:, :, 0], x[:, :, -1] - x[:, :, 0]),
                ("addition", np.diff(y), np.diff(x)),
            ):
                output.append(
                    {"panel": p, "metric": metric, "method": k, **stats(ref, guess)}
                )
    csv_out("errors.csv", output, OUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        run(args.jobs)
    report()
