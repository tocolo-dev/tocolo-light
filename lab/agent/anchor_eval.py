"""Check model-blind updates against independent integer calculations."""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import anchor_cases as cases
import anchor_truth as truth
import anchor_worker as worker
import energy
import numpy as np
import stand
from adapt_inputs import read
from build import digest
from cache_lab import csv_out, json_out
from fragments import split
from labels import EXACT, model
from traces import HERE
from truth import MODELS

SCALE = 1 << 24
OUT = truth.OUTPUT


def scaled(state, c, lengths):
    start = state[:, :1]
    ratio = np.minimum((c * SCALE + start // 2) // start, 2 * SCALE)
    growth = ((state - start) * ratio + SCALE // 2) // SCALE
    return np.clip(c + growth, 1, lengths)


def sizes(data):
    return np.cumsum([[len(x.encode()) for x in episode] for episode in data], axis=1)


def formula(seed, raw, common, scanned, lengths):
    c = seed[:, None]
    assert (c > 0).all() and (c <= lengths[:, :1]).all()
    pick = abs(raw[:, :, 0] - seed).argmin(axis=0)
    chosen = raw[pick, np.arange(len(seed))]
    return pick, {
        "density": (lengths * c + lengths[:, :1] // 2) // lengths[:, :1],
        "bytes_add": np.c_[c, c + np.cumsum((np.diff(lengths) + 3) // 4, axis=1)],
        "shared": c + common - common[:, :1],
        "scaled": scaled(common, c, lengths),
        "scaled_scan": scaled(scanned, c, lengths),
        "nearest": c + chosen - chosen[:, :1],
        "near_scale": scaled(chosen, c, lengths),
    }


def check_pieces(name, i, key, data, seed, expected):
    # Keep the same prefix and split only the additions.
    f = cases.BASE / name / f"pieces-{i}.json"
    count = 64
    if key == "scaled":
        rows = []
        for parts, c in zip(data, seed.tolist(), strict=True):
            pieces = [parts[0]]
            for chunk in parts[1:]:
                pieces.extend(split(chunk, count))
            rows.append([pieces, c])
        json_out(f, rows)
    with worker.worker(i, key, f) as (_, n, cmd):
        assert n == len(data) and cmd("seed", 1) > 0 and cmd("advance", 1) > 0
        a = np.array(cmd("values", 0)).reshape(cases.STEPS * count + 1, n).T
    np.testing.assert_array_equal(a[:, ::count], expected)


def simulate(name, jobs, score):
    y = truth.reference(name)
    data = cases.episodes(name)
    file = truth.unseeded(name)
    assert read(file) == [[e, 0] for e in data]
    raw = np.stack([truth.run(worker.worker(i, "auto", file)) for i in cases.ROUTES])
    common = truth.run(worker.worker(0, "shared_auto", file))
    scanned = truth.run(worker.worker(0, "shared_scan", file))
    lengths = sizes(data)
    original = read(HERE.parent / "cache/plain_packs.json")
    meta = {
        "binary": worker.verify(),
        "labels": digest(truth.PINS),
        "inputs": digest(file),
    }
    group = np.where(lengths[:, 0] >= 32768, "long", "short")
    if name == "records":
        assert (group == "long").sum() == 66

    def compare(i):
        values = {}
        routes = []
        path = stand.PACKS / stand.filename(i, "plain128")
        assert digest(path) == original[path.name]
        truth0 = y[i][:, 0]
        for offset in (0, 500):
            seeded = truth0 + offset
            f = cases.BASE / name / f"known-{i}-{offset}.json"
            pick, estimates = formula(seeded, raw, common, scanned, lengths)
            routes.append(
                {
                    "format": name,
                    "profile": i,
                    "offset": offset,
                    **{
                        "choice_" + str(k): int((pick == j).sum())
                        for j, k in enumerate(cases.ROUTES)
                    },
                }
            )
            methods = worker.OFFSET if offset else estimates
            if score:
                json_out(
                    f, [[row, int(c)] for row, c in zip(data, seeded, strict=True)]
                )
            for k in methods:
                if score:
                    measured = truth.run(worker.worker(i, k, f))
                    np.testing.assert_array_equal(
                        measured, estimates[k], err_msg=f"{name}/{i}/{k}/{offset}"
                    )
                    if k in (*worker.OFFSET, "scaled_scan") and not offset:
                        check_pieces(name, i, k, data, seeded, measured)
                values[k + ("_500" if offset else "")] = estimates[k] - offset
            if not offset:
                values["original"] = truth.run(
                    energy.worker(str(worker.EXE), [f, path], "rolling:" + model(i))
                )
                if i in MODELS:
                    values["named"] = truth.run(worker.worker(i, "rolling", f))
        assert all((v[:, 0] == truth0).all() for v in values.values())
        prediction = {
            "meta": dict(meta, profile=i, original=digest(path)),
            "counts": {k: x.tolist() for k, x in values.items()},
        }
        saved = cases.BASE / name / f"checked-{i}.json"
        if score:
            json_out(saved, prediction)
        assert read(saved) == prediction
        records = []
        for k, v in values.items():
            for m, (a, b) in ac.comparison(y[i], v).items():
                d = (a - b).ravel()
                records.append(
                    {
                        "format": name,
                        "profile": i,
                        "method": k,
                        "metric": m,
                        "abs_error": int(abs(d).sum()),
                        "miss512": int((d >= 512).sum()),
                        "severe": int(((d >= 512) & (d * 10 > a.ravel())).sum()),
                        **ac.stats(a, b),
                    }
                )
        print("verified", name, i, flush=True)
        return records, routes

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        output = list(pool.map(compare, EXACT))
    records = [r for batch, _ in output for r in batch]
    choices = [r for _, batch in output for r in batch]
    bounds = []
    for profiles in (MODELS, EXACT):
        for metric, op in [("delta", np.diff), ("end", lambda v: v[:, -1])]:
            candidates = []
            for i, j in itertools.combinations(profiles, 2):
                a, b = op(y[i]), op(y[j])
                dist = int(abs(a - b).sum())
                mass = int((a + b).sum())
                candidates.append((dist / mass, i, j, dist, mass))
            frac, i, j, dist, mass = max(candidates)
            bounds.append(
                {
                    "format": name,
                    "profiles": len(profiles),
                    "metric": metric,
                    "left": i,
                    "right": j,
                    "distance": dist,
                    "tokens": mass,
                    "min_worst_wape": round(100 * frac, 6),
                }
            )
    return records, choices, bounds


def summarize(data):
    result = []
    for name in cases.FORMATS:
        for profiles in (MODELS, tuple(i for i in EXACT if i not in MODELS), EXACT):
            for method in sorted({x["method"] for x in data}):
                if method == "named" and profiles != MODELS:
                    continue
                for metric in ("delta", "end"):
                    a = [
                        r
                        for r in data
                        if r["format"] == name
                        and r["method"] == method
                        and r["metric"] == metric
                        and r["profile"] in profiles
                    ]
                    assert len(a) == len(profiles)
                    worst = max(a, key=lambda x: x["wape_pct"])
                    result.append(
                        {
                            "format": name,
                            "profiles": len(a),
                            "metric": metric,
                            "method": method,
                            "passed": sum(r["wape_pct"] <= 5 for r in a),
                            "worst_profile": worst["profile"],
                            "worst_wape": worst["wape_pct"],
                            "median_wape": round(
                                float(np.median([r["wape_pct"] for r in a])), 6
                            ),
                            **{
                                k: sum(r[k] for r in a)
                                for k in (
                                    "observations",
                                    "under10",
                                    "miss512",
                                    "severe",
                                )
                            },
                            "largest_under": max(r["largest_under"] for r in a),
                        }
                    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    truth.report()
    worker.verify()
    batches = [simulate(key, args.jobs, args.op == "score") for key in cases.FORMATS]
    for j, key in enumerate(("accuracy", "choices", "bound")):
        data = [r for batch in batches for r in batch[j]]
        csv_out(key + ".csv", data, OUT)
        if j == 0:
            csv_out("summary.csv", summarize(data), OUT)
