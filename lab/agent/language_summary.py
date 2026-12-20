"""Check the effect of including both Qwen versions in non-agent results."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor

import adapt_domains as domains
import adapt_worker
import language_cases as cases
import language_fit
import numpy as np
from adapt_inputs import read
from build import digest, verify_export
from cache_lab import csv_out, json_out
from traces import REPORT
from truth import MODELS

ROOT = REPORT / "languages"
METHODS = {"standard": "pair", "balanced": "fit_pair", cases.CHOICE: "mixed_pair"}


def rows(folder, name):
    with (folder / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def previous(k):
    a, b = [read(domains.OUT / f"{k}-{i}.json")["counts"]["regular"] for i in (10, 11)]
    for i, y in zip((10, 11), (a, b), strict=True):
        prior = next(
            r
            for r in rows(REPORT / "domains", "summary")
            if r["suite"] == k and r["method"] == "regular" and r["profile"] == str(i)
        )
        assert len(y) == int(prior["observations"]) and sum(y) == int(prior["tokens"])
    d = [abs(x - y) for x, y in zip(a, b, strict=True)]
    return {
        "group": "all",
        "cases": str(len(a)),
        "qwen35": str(sum(a)),
        "qwen4": str(sum(b)),
        "different": str(sum(e > 0 for e in d)),
        "absolute": str(sum(d)),
        "worst": str(max(d)),
    }


def summary(folder=ROOT, suites=(*domains.SUITES, *cases.SUITES)):
    assert digest(language_fit.FROZEN) == cases.meta()["fit"]
    screen = rows(REPORT, "language_screen")
    references, out = [], []
    for k in suites:
        if k in domains.SUITES:
            ref = previous(k)
            observations = [
                dict(r, method=METHODS[r["method"]])
                for r in screen
                if r["panel"] == k and r["method"] in METHODS
            ]
        else:
            ref = rows(folder, k + "_references")[0]
            observations = [r for r in rows(folder, k) if r["group"] == "all"]
        references.append({"suite": k, **ref})
        assert ref["group"] == "all"
        for method in dict.fromkeys(r["method"] for r in observations):
            values = [r for r in observations if r["method"] == method]
            assert sorted(int(r["profile"]) for r in values) == list(MODELS)
            for result in ("primary", "all_five"):
                part = [
                    r for r in values if result == "all_five" or r["profile"] != "10"
                ]

                def total(field, part=part):
                    return sum(int(r[field]) for r in part)

                count = total("tokens")
                out.append(
                    {
                        "suite": k,
                        "method": method,
                        "pool": result,
                        "tokens": count,
                        "observations": total("observations"),
                        "abs_error": total("abs_error"),
                        "signed_error": total("signed_error"),
                        "wape_pct": round(100 * total("abs_error") / count, 6),
                        "bias_pct": round(100 * total("signed_error") / count, 6),
                        "under10": total("under10"),
                        "worst_profile_pct": max(float(r["wape_pct"]) for r in part),
                        "largest_under": max(int(r["largest_under"]) for r in part),
                    }
                )
    csv_out("reference_differences.csv", references, folder)
    csv_out("transfer.csv", out, folder)


def check_labels(jobs):
    verify_export()
    adapt_worker.check()
    labels = read(language_fit.LABELS)
    assert labels == language_fit.targets()
    data = language_fit.joined()
    path = language_fit.ROOT / "joined-cases.json"
    json_out(path, [[[s[:1], s[1:]], 0] for s in data])

    def compare(i):
        raw = read(language_fit.ROOT / f"y-{i}.json")
        with adapt_worker.worker(i, "regular", path) as (_, n, cmd):
            assert n == len(data) and cmd("whole", 1) > 0
            actual = cmd("values", 0)[:n]
        np.testing.assert_array_equal(actual, raw)
        return np.asarray(actual)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        values = dict(zip(MODELS, pool.map(compare, MODELS), strict=True))
    rows = []
    for i in MODELS:
        a = values[i]
        rows.append(
            {
                "profile": i,
                "observations": len(a),
                "tokens": int(a.sum()),
                "reference": labels["counts"][str(i)],
                "tocolo_differ": 0,
                "vs_qwen4": int(np.count_nonzero(a - values[11])),
            }
        )
    csv_out("joined_controls.csv", rows, ROOT)
    print(sum(len(a) for a in values.values()), "training counts verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--prospect", action="store_true")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.prospect:
        import prospect_cases

        prospect_cases.meta()
        summary(REPORT / "prospect", prospect_cases.SUITES)
    else:
        check_labels(args.jobs)
        summary()
