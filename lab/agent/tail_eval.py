"""Measure the frozen candidate and both controls on the independent tail checks."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adapt_worker
import family_eval
import numpy as np
import tail_fit as fit
import tail_inputs as src
import tail_labels as labels
import tail_screen as screen
from adapt_inputs import read
from build import digest, verify_export
from cache_lab import csv_out, json_out
from labels import EXACT
from residual_cases import pin
from traces import HERE

PINS = HERE / "tail_predictions.json"
DRAW_COUNT = 10000


def path(name, i):
    return src.BASE / name / f"out-{i}.json"


def markers():
    return {
        "reference": digest(labels.TEST),
        "selection": digest(labels.CHOICE),
        "worker": digest(adapt_worker.EXE),
    }


def manifest():
    return {
        **markers(),
        "output": {
            name: {str(i): digest(path(name, i)) for i in EXACT}
            for name in labels.GROUPS
        },
    }


def compare(name, variants, jobs, score):
    agents = name in src.FORMATS
    episodes = src.data(name) if agents else []
    params = markers()

    def one(i):
        f = path(name, i)
        y = labels.targets(name, i)
        meta = dict(params, group=name, profile=i)
        if score:
            with tempfile.TemporaryDirectory(dir=src.BASE) as work:
                file = labels.inputs(name)
                controls = ["regular", "bytes4"]
                if agents:
                    file = Path(work) / "inputs.json"
                    json_out(
                        file,
                        [
                            [row, int(n)]
                            for row, n in zip(episodes, y[:, 0], strict=True)
                        ],
                    )
                    controls.extend(["stream", "bytes_add"])
                known = {
                    m: family_eval.call(i, m, file, agents).tolist() for m in controls
                }
                values = {k: screen.run(i, k, file, agents) for k in variants}
                values["bytes4"] = {"end": known.pop("bytes4")}
                if agents:
                    values["bytes4"]["delta"] = known.pop("bytes_add")
                json_out(f, {"meta": meta, "known": known, "values": values})
        d = read(f)
        assert d["meta"] == meta and list(d["values"]) == [*variants, "bytes4"]
        assert list(d["known"]) == (["regular", "stream"] if agents else ["regular"])
        for m, v in d["known"].items():
            np.testing.assert_array_equal(v, y, err_msg=f"{name}/{m}/{i}")
        for methods in d["values"].values():
            assert set(methods) == ({"delta", "end"} if agents else {"end"})
        return y, d["values"]

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return dict(zip(EXACT, pool.map(one, EXACT), strict=True))


def changes(name, metric, rows, choice):
    # Each column sums within one source text. This keeps the original
    # documents intact across all 19 profiles and all of their additions.
    n = len(next(iter(rows.values()))[0])
    v = np.zeros((5, n), dtype="i8")
    for y, estimates in rows.values():
        a, b = screen.pairs(y, estimates[fit.CONTROL][metric], metric)
        _, c = screen.pairs(y, estimates[choice][metric], metric)
        z = (
            a,
            np.ones_like(a),
            abs(c - a) - abs(b - a),
            (10 * c < 9 * a).astype("i8") - (10 * b < 9 * a),
            (10 * c > 11 * a).astype("i8") - (10 * b > 11 * a),
        )
        for result, x in zip(v, z, strict=True):
            result += x.reshape(n, -1).sum(axis=1)
    # Bound peak memory even for the larger collection. Entries 0 and 1
    # are denominators for WAPE and the percentages of cases, respectively.
    rng = np.random.default_rng(20261220)
    blocks = []
    for _ in range(DRAW_COUNT // 100):
        draws = rng.integers(0, n, size=(100, n))
        blocks.append(np.vstack([r[draws].sum(axis=1) for r in v]))
    sims = np.hstack(blocks)
    totals = v.sum(axis=1)
    for k, d, label in ((2, 0, "wape"), (3, 1, "under10"), (4, 1, "over10")):
        lo, hi = np.quantile(100 * sims[k] / sims[d], [0.025, 0.975])
        yield {
            "group": name,
            "metric": metric,
            "effect": label,
            "question_or_text": n,
            "resamples": DRAW_COUNT,
            "denominator": int(totals[d]),
            "difference": int(totals[k]),
            "change_pp": round(100 * float(totals[k]) / int(totals[d]), 6),
            "low": round(float(lo), 6),
            "high": round(float(hi), 6),
        }


def summary(rows):
    names = [*labels.GROUPS, "combined"]
    for name in names:
        for k in dict.fromkeys(r["variant"] for r in rows):
            for m in ("delta", "end") if name in src.FORMATS else ("end",):
                groups = src.GROUPS if name == "combined" else (name,)
                records = [
                    r
                    for r in rows
                    if r["group"] in groups and r["variant"] == k and r["metric"] == m
                ]
                assert len(records) == len(EXACT) * len(groups)
                worst = max(records, key=lambda r: r["wape"])
                amounts = {
                    f: sum(r[f] for r in records)
                    for f in (
                        "observations",
                        "tokens",
                        "error",
                        "bias",
                        "under10",
                        "over10",
                        "under512",
                    )
                }
                yield {
                    "group": name,
                    "variant": k,
                    "metric": m,
                    "wape": screen.pooled(records),
                    "bias_pct": round(100 * amounts["bias"] / amounts["tokens"], 6),
                    "worst_wape": worst["wape"],
                    "worst_profile": worst["profile"],
                    "worst_group": worst["group"],
                    "passed": sum(r["wape"] <= 5 for r in records),
                    "pairs": len(records),
                    **amounts,
                    "worst": max(r["worst"] for r in records),
                }


def main(args):
    verify_export()
    adapt_worker.check()
    fit.check()
    labels.check(False)
    choice = screen.check()
    assert choice != fit.CONTROL
    variants = [screen.OLD, fit.CONTROL, choice]
    if args.op == "report":
        assert read(PINS) == manifest()
    scores = []
    ci = []
    for name in labels.GROUPS:
        outputs = compare(name, variants, args.jobs, args.op == "score")
        for i, (y, estimates) in outputs.items():
            for k, methods in estimates.items():
                for metric, v in methods.items():
                    a, b = screen.pairs(y, v, metric)
                    scores.append(screen.stats(name, i, k, metric, a, b))
        for m in ("delta", "end") if name in src.FORMATS else ("end",):
            ci.extend(changes(name, m, outputs, choice))
        print("checked", name, len(scores), flush=True)
    pin(PINS, manifest())
    rows = list(summary(scores))
    for name, data in (("test", scores), ("summary", rows), ("intervals", ci)):
        csv_out(name + ".csv", data, screen.OUTPUT)
    for r in rows:
        if r["variant"] in (fit.CONTROL, choice):
            print(
                r["group"],
                r["metric"],
                r["variant"],
                r["wape"],
                r["under10"],
                r["passed"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(args)
