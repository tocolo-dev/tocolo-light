"""Compare calibrated packs on previous data, including inputs from other domains."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import adapt_fit as fit
import agent_counts as ac
import balance
import numpy as np
import repetition
import residuals
import stand_run
import warning_eval
from cache_lab import csv_out
from traces import REPORT
from truth import MODELS

DEV = {**repetition.PANELS, "fourth": warning_eval.PANEL}
CHOICES = ("original", *fit.VARIANTS)


def updates(i, k, x, y):
    raw = fit.score(fit.table(k, i), x)
    changes = raw.reshape(y.shape[0], -1).cumsum(axis=1)
    return np.c_[y[:, 0], y[:, :1] + ((changes + 32) // 64)]


def whole(i, k, x, n):
    return np.clip((fit.score(fit.table(k, i), x, updates=False) + 32) // 64, 1, n)


def measured(row, k, truth, pred):
    diff = truth - pred
    return dict(
        **row,
        method=k,
        **ac.stats(truth, pred),
        big=int((diff >= 512).sum()),
        severe=int(((diff >= 512) & (diff * 10 > truth)).sum()),
        abs_error=int(abs(diff).sum()),
        signed_error=int(-diff.sum()),
    )


def summary(choices, prefix):
    import csv
    import statistics

    report = []
    all_rows = list(csv.DictReader((REPORT / (prefix + "_screen.csv")).open()))
    for k in choices:
        for i in (*map(str, MODELS), "pooled"):
            rows = [
                r
                for r in all_rows
                if r["method"] == k
                and (r["profile"] == i or (i == "pooled" and r["profile"] != "10"))
            ]
            for section in ("delta", "end", "other"):
                sub = [r for r in rows if r["metric"] == section]
                assert len(sub) == (8 if section == "other" else 4) * (
                    4 if i == "pooled" else 1
                )

                def total(key, source=sub):
                    return sum(int(r[key]) for r in source)

                report.append(
                    {
                        "profile": i,
                        "method": k,
                        "metric": section,
                        "cases": len(sub),
                        "observations": total("observations"),
                        "tokens": total("tokens"),
                        "wape": round(100 * total("abs_error") / total("tokens"), 6),
                        "bias": round(100 * total("signed_error") / total("tokens"), 6),
                        "avg_pct": round(
                            statistics.mean(float(r["wape_pct"]) for r in sub), 6
                        ),
                        "worst_pct": max(float(r["wape_pct"]) for r in sub),
                        "under10": total("under10"),
                        "big": total("big"),
                        "severe": total("severe"),
                        "worst_under": max(int(r["largest_under"]) for r in sub),
                    }
                )
    csv_out(prefix + "_summary.csv", report, REPORT)


def screen(jobs, choices=CHOICES, prefix="adapt"):
    fit.verify()
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:

        def run(name, data, truth, text=None):
            print("scoring", name, flush=True)
            delta = residuals.points(data, updates=True) if text is None else None
            joined = ["".join(row) for row in data] if text is None else text
            lengths = np.array([len(t.encode()) for t in joined])
            complete = residuals.points(joined, updates=False)

            def part(key):
                i, k = key
                y = truth[i]["truth"]
                common = {"panel": name, "profile": i}
                raw = whole(i, k, complete, lengths)
                if delta is None:
                    return [measured(dict(**common, metric="other"), k, y, raw)]
                x = updates(i, k, delta, y)
                if k == "original":
                    np.testing.assert_array_equal(x, truth[i]["rolling"])
                    np.testing.assert_array_equal(raw, truth[i]["scan"][:, -1])
                return [
                    measured(dict(**common, metric="delta"), k, np.diff(y), np.diff(x)),
                    measured(dict(**common, metric="end"), k, y[:, -1], raw),
                ]

            import itertools

            for result in pool.map(part, itertools.product(MODELS, choices)):
                rows.extend(result)

        for tag, panel in DEV.items():
            run(tag, panel.episodes(), {i: ac.read(i, panel) for i in MODELS})
        for tag, source in [("7", stand_run), ("8", balance)]:
            for g in source.inputs.LARGE:
                texts = json.loads(source.STUDY.path(g).read_bytes())
                truth = {i: {"truth": source.STUDY.answers(i, g)["y"]} for i in MODELS}
                run(tag + "_" + g, None, truth, text=texts)
    csv_out(prefix + "_screen.csv", rows, REPORT)
    summary(choices, prefix)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    screen(p.parse_args().jobs)
