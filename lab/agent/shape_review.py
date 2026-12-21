"""Post hoc checks of the frozen structural fit, with no reselection."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import diagnose
import family_eval
import family_truth as ref
import limits
import numpy as np
import prospect_cases
import retention
import shape_cases as cases
import shape_confirm as confirm
import shape_fit as fit
import shape_select as screen
from adapt_inputs import read
from cache_lab import csv_out
from labels import EXACT
from web_screen import moments


def control(panel, pool, key):
    targets = ref.verify(panel)
    y = np.stack([targets[i] for i in EXACT])
    agent = panel in ref.AGENT

    def count(job):
        i, k = job
        path = (
            ref.BASE / panel / f"inputs-{i}.json"
            if agent
            else prospect_cases.ROOT / panel / "cases.json"
        )
        return family_eval.call(
            i, "dual_roll" if agent else "dual_pair", path, agent, pack=fit.pack(k, i)
        )

    for k in (screen.BASE, key):
        x = np.stack(list(pool.map(count, [(i, k) for i in EXACT])))
        assert x.shape == y.shape and x.min() > 0
        if k == screen.BASE:
            np.testing.assert_array_equal(x, np.load(retention.array(panel, "t16p10")))
        if agent:
            np.testing.assert_array_equal(x[:, :, 0], y[:, :, 0])
            xy = [
                ("final", y[:, :, -1], x[:, :, -1]),
                ("net", y[:, :, -1] - y[:, :, 0], x[:, :, -1] - x[:, :, 0]),
            ]
        else:
            xy = [("whole", y, x)]
        for metric, truth, actual in xy:
            yield {"panel": panel, "metric": metric, "fit": k, **moments(truth, actual)}


def review(jobs):
    key = screen.choice()
    assert read(confirm.META) == confirm.signature()
    assert read(fit.PINS) == fit.tables()
    limits.test()
    diagnoses, extremes, budgets = [], [], []

    def score(data, i):
        return diagnose.sample(data, i, weights=fit.pack(key, i), wider=True)

    for panel in cases.PANELS:
        data = confirm.estimates(panel)
        y = data["regular"]
        for method, values in data.items():
            if method == "regular":
                continue
            for limit in limits.BUDGETS:
                row = limits.decisions(y, values, limit, False)
                budgets.append(
                    {"panel": panel, "method": method, "limit": limit, **row}
                )
        a, b = diagnose.decompose(
            panel,
            dict(data, chosen=data[key]),
            lambda f, p=panel: read(confirm.path(p, f) / "text.json"),
            score,
        )
        diagnoses.extend(a)
        extremes.extend(b)
    csv_out("diagnosis.csv", diagnoses, confirm.OUTPUT)
    csv_out("extremes.csv", extremes, confirm.OUTPUT)
    csv_out("budgets.csv", budgets, confirm.OUTPUT)
    assert read(ref.PINS) == ref.meta()
    assert read(retention.WORK / "all_checks.json") == retention.signature()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = [r for p in ref.SUITES for r in control(p, pool, key)]
    csv_out("controls.csv", rows, confirm.OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    review(args.jobs)
