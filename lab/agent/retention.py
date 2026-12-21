"""Check for calibration regressions outside long search on earlier data.

Hold every sample location fixed. Compare the six natural-text suites using
the existing one-shot estimator, and the four coding panels using rolling
deltas conditioned on a known initial count. All these sets are development
inputs for this round.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import adapt_worker
import family_eval
import family_fit
import family_truth as ref
import numpy as np
import passage_fit
import prospect_cases
import structure_fit
import variance_fit
import web_fit
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import REPORT, ROOT
from web_screen import moments

WORK = ROOT / "retention"
OUT = REPORT / "retention"
PACKS = {
    "web000": web_fit,
    "web444": web_fit,
    **{k: structure_fit for k in structure_fit.KEYS if k != "tiles0"},
    **{k: passage_fit for k in passage_fit.KEYS if not k.endswith("p00")},
    **{k: variance_fit for k in variance_fit.KEYS},
}


def array(panel, k):
    return WORK / f"{panel}-{k}.npy"


def signature():
    return {
        "build": digest(adapt_worker.EXE),
        "truth": digest(ref.PINS),
        "fits": {fit.WORK.name: digest(fit.PINS) for fit in PACKS.values()},
        "scores": {
            array(p, k).name: digest(array(p, k)) for p in ref.SUITES for k in PACKS
        },
    }


def compute(panel, pool):
    y = ref.verify(panel)
    agents = panel in ref.AGENT
    path = ref.BASE / panel
    method = "dual_roll" if agents else "dual_pair"
    episodes = ref.raw(panel) if agents else None
    files = {}
    meta = {
        "worker": digest(adapt_worker.EXE),
        "reference": digest(ref.PINS),
        "fit": digest(family_fit.PINS),
        "collection": panel,
    }
    old = []
    for i in EXACT:
        files[i] = (
            path / f"inputs-{i}.json"
            if agents
            else prospect_cases.ROOT / panel / "cases.json"
        )
        if agents:
            assert read(files[i]) == [
                [list(e), int(t)] for e, t in zip(episodes, y[i][:, 0], strict=True)
            ]
        data = read(path / f"predictions-{i}.json")
        assert data["meta"] == dict(meta, profile=i)
        old.append(data["counts"][method])
    prior = np.stack(old)

    for k, fit in PACKS.items():

        def task(i, k=k, fit=fit):
            return family_eval.call(i, method, files[i], agents, pack=fit.pack(k, i))

        x = np.stack(list(pool.map(task, EXACT)))
        assert x.shape == prior.shape and x.min() > 0
        if k == "web000":
            np.testing.assert_array_equal(x, prior)
        if k == "var0":
            np.testing.assert_array_equal(
                x, np.load(array(panel, variance_fit.choice()))
            )
        if agents:
            np.testing.assert_array_equal(
                x[:, :, 0], np.stack([y[i][:, 0] for i in EXACT])
            )
        np.save(array(panel, k), x)
    print(panel, prior.size, "per fit", len(PACKS), "fits", flush=True)


def run(jobs):
    assert ref.meta() == read(ref.PINS)
    for fit in (web_fit, structure_fit, passage_fit, variance_fit):
        assert fit.meta() == read(fit.PINS)
    WORK.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for panel in ref.SUITES:
            compute(panel, pool)
    pin(WORK / "all_checks.json", signature())


def report():
    assert read(WORK / "all_checks.json") == signature()
    rows = []
    for panel in ref.SUITES:
        y = np.stack([ref.labels(panel, i) for i in EXACT])
        for k in PACKS:
            x = np.load(array(panel, k))
            if panel in ref.AGENT:
                # Compare the entire ending prompt and, separately, the net
                # change since the known prefix. The latter has no free prefix.
                pairs = [
                    ("final", y[:, :, -1], x[:, :, -1]),
                    ("net", y[:, :, -1] - y[:, :, 0], x[:, :, -1] - x[:, :, 0]),
                ]
            else:
                pairs = [("whole", y, x)]
            for metric, target, guess in pairs:
                rows.append(
                    {
                        "panel": panel,
                        "metric": metric,
                        "fit": k,
                        **moments(target, guess),
                    }
                )
    csv_out("controls.csv", rows, OUT)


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
