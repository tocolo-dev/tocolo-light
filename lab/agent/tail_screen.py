"""Choose one change on earlier panels. No reserved label file is opened."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import adapt_worker
import agent_counts as ac
import family_eval
import family_fit
import family_truth
import numpy as np
import prospect_cases as coding
import tail_fit as fit
import tail_inputs as src
import tail_labels as labels
from adapt_inputs import read
from build import digest, verify_export
from cache_lab import csv_out, json_out
from labels import EXACT
from residual_cases import pin
from traces import REPORT

OUTPUT = REPORT / "tail"
ROOT = src.BASE / "dev"
OLD = "original"
COMPARISONS = [OLD, *fit.KEYS]
TEXT = coding.SUITES
AGENT = src.FORMATS
TESTS = [(f, m) for f in AGENT for m in ("delta", "end")]


def pack(k, i):
    return family_fit.original(i) if k == OLD else fit.pack(k, i)


def run(i, k, path, agents):
    f = pack(k, i)
    return {
        m: family_eval.call(i, mode, path, agents, pack=f).tolist()
        for m, mode in (
            (("delta", "rolling"), ("end", "pair")) if agents else (("end", "pair"),)
        )
    }


def pairs(truth, v, m):
    x = np.array(v, dtype="i8")
    assert x.shape == truth.shape and x.min() > 0
    if m == "delta":
        np.testing.assert_array_equal(x[:, 0], truth[:, 0])
    return ac.comparison(truth, x)[m] if x.ndim == 2 else (truth, x)


def stats(name, i, k, m, y, x):
    return {
        "group": name,
        "profile": i,
        "variant": k,
        "metric": m,
        "observations": int(y.size),
        "tokens": int(y.sum()),
        "error": int(abs(y - x).sum()),
        "bias": int((x - y).sum()),
        "wape": round(100 * int(abs(y - x).sum()) / int(y.sum()), 6),
        "under10": int((10 * x < 9 * y).sum()),
        "over10": int((10 * x > 11 * y).sum()),
        "under512": int((y - x >= 512).sum()),
        "worst": int((y - x).max(initial=0)),
    }


def evaluate(name, jobs, score):
    agents = name in AGENT
    # Verify both the labels and actual strings supplied to the Rust process.
    truth = family_truth.verify(name)
    root = family_truth.BASE / name
    source = coding.episodes(name) if agents else None
    meta = {
        "fit": digest(fit.PINS),
        "reference": digest(family_truth.PINS),
        "worker": digest(adapt_worker.EXE),
    }

    def one(i):
        y = truth[i]
        file = ROOT / name / f"output-{i}.json"
        params = dict(meta, profile=i, group=name)
        if score:
            path = coding.ROOT / name / "cases.json"
            if agents:
                path = root / f"inputs-{i}.json"
                assert read(path) == [
                    [row, int(count)]
                    for row, count in zip(source, y[:, 0], strict=True)
                ]
            results = {k: run(i, k, path, agents) for k in COMPARISONS}
            json_out(file, {"meta": params, "values": results})
        d = read(file)
        assert d["meta"] == params and list(d["values"]) == COMPARISONS
        old = read(root / f"predictions-{i}.json")["counts"]
        rows = []
        for k, vals in d["values"].items():
            for m, v in vals.items():
                if k in (OLD, fit.CONTROL):
                    prior = (
                        ("rolling", "dual_roll")
                        if m == "delta"
                        else ("pair", "dual_pair")
                    )
                    assert v == old[prior[0] if k == OLD else prior[1]]
                rows.append(stats(name, i, k, m, *pairs(y, v, m)))
        return rows

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return [r for batch in pool.map(one, EXACT) for r in batch]


def pooled(values):
    return round(
        100 * sum(r["error"] for r in values) / sum(r["tokens"] for r in values), 6
    )


def summarize(rows):
    result = {}
    for k in COMPARISONS:
        values = [r for r in rows if r["variant"] == k]
        other = [r for r in values if r["group"] in TEXT]
        assert len(other) == 114 and sum(r["observations"] for r in other) == 387657
        worst = max(other, key=lambda r: r["wape"])
        r = {
            "variant": k,
            "text_wape": pooled(other),
            "worst": worst["wape"],
            "collection": worst["group"],
            "profile": worst["profile"],
            "passed": sum(t["wape"] <= 5 for t in other),
            "under": sum(t["under10"] for t in other),
            "over": sum(t["over10"] for t in other),
        }
        for name, m in TESTS:
            v = [t for t in values if t["group"] == name and t["metric"] == m]
            assert len(v) == len(EXACT)
            stem = name + "_" + m
            r[stem] = pooled(v)
            r[stem + "_max"] = max(t["wape"] for t in v)
            r[stem + "_under"] = sum(t["under10"] for t in v)
        result[k] = r
    return result


def choose(candidates):
    ctl = candidates[fit.CONTROL]
    live = []
    for k, r in candidates.items():
        stable = (
            all(
                r[f"{g}_{m}_max"] < 2 and r[f"{g}_{m}"] <= ctl[f"{g}_{m}"] + 0.1
                for g, m in TESTS
            )
            and r["text_wape"] <= ctl["text_wape"] + 0.1
        )
        r["stable"] = int(stable)
        r["pass"] = int(
            stable
            and 5 * r["under"] <= 4 * ctl["under"]
            and 10 * r["over"] <= 11 * ctl["over"]
            and r["passed"] == 114
        )
        if stable and k in fit.KEYS[1:]:
            live.append(r)
    if not live:
        return fit.CONTROL
    if any(r["pass"] for r in live):
        return min(
            (r for r in live if r["pass"]), key=lambda r: (r["under"], r["text_wape"])
        )["variant"]
    return min(live, key=lambda r: (-r["passed"], r["under"]))["variant"]


def check():
    choice = read(labels.CHOICE)
    assert choice["reservation"] == digest(src.TEST) and choice["fit"] == digest(
        fit.PINS
    )
    assert choice["screen"] == digest(OUTPUT / "screen.csv") and choice[
        "all"
    ] == digest(OUTPUT / "development.csv")
    return choice["choice"]


def main(score, jobs):
    verify_export()
    adapt_worker.check()
    fit.check()
    assert family_truth.meta() == read(family_truth.PINS)
    rows = []
    for name in (*TEXT, *AGENT):
        rows.extend(evaluate(name, jobs, score))
        print("checked", name, len(rows), flush=True)
    table = summarize(rows)
    winner = choose(table)
    csv_out("development.csv", rows, OUTPUT)
    csv_out("screen.csv", list(table.values()), OUTPUT)
    pin(
        labels.CHOICE,
        {
            "reservation": digest(src.TEST),
            "fit": digest(fit.PINS),
            "choice": winner,
            "passed": bool(table[winner]["pass"]),
            "screen": digest(OUTPUT / "screen.csv"),
            "all": digest(OUTPUT / "development.csv"),
        },
    )
    assert check() == winner
    print("chosen", winner, "pass", table[winner]["pass"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(args.op == "score", args.jobs)
