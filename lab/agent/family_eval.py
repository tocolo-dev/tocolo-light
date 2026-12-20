"""Replay 19 named Rust profiles. The frozen inputs and byte loop are unchanged."""

import argparse
import csv
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adapt_worker
import agent_counts as ac
import energy
import family_fit as fit
import family_truth as reference
import numpy as np
import prospect_cases as cases
from adapt_inputs import read
from build import digest, verify_export
from cache_lab import PROJECT, csv_out, json_out
from family_labels import OUTPUT
from labels import EXACT, PROFILES, model
from traces import REPORT
from truth import MODELS

AGENTS = {
    "regular": "regular",
    "stream": "stream",
    "bytes4": "bytes4",
    "bytes_add": "bytes_add",
    "pair": "pair",
    "rolling": "rolling",
    "dual_pair": "pair",
    "dual_roll": "rolling",
}
TEXT = {
    k: v for k, v in AGENTS.items() if k in ("regular", "bytes4", "pair", "dual_pair")
}


def call(i, method, path, agents, *, modes=AGENTS, pack=None):
    mode = modes[method]
    files = [path]
    if mode in ("pair", "rolling", "auto", "scan"):
        if pack is None:
            pack = fit.pack(i) if method.startswith("dual_") else fit.original(i)
        files.append(pack)
    with energy.worker(str(adapt_worker.EXE), files, mode + ":" + model(i)) as (
        _,
        n,
        cmd,
    ):
        if agents:
            assert cmd("seed", 1) > 0 and cmd("advance", 1) > 0
            x = np.array(cmd("values", 0)).reshape(-1, n).T
            if mode in ("regular", "pair", "bytes4", "sampled", "scan", "legacy"):
                assert cmd("whole", 1) > 0
                np.testing.assert_array_equal(x[:, -1], cmd("values", 0)[:n])
            return x
        assert cmd("whole", 1) > 0
        return np.array(cmd("values", 0)[:n])


def statistics(key, i, k, metric, y, x):
    d = (y - x).ravel()
    return {
        "collection": key,
        "profile": i,
        "method": k,
        "metric": metric,
        "abs_error": int(abs(d).sum()),
        "signed_error": int(-d.sum()),
        "miss512": int((d >= 512).sum()),
        "severe": int(((d >= 512) & (10 * d > y.ravel())).sum()),
        **ac.stats(y, x),
    }


def validate_prior(key, agents, output):
    if key.startswith("short_"):
        path = REPORT / "anchor" / "accuracy.csv"
        ref = {
            (r["profile"], r["method"], r["metric"]): r
            for r in csv.DictReader(path.open())
            if r["format"] == key[6:]
        }
        mapping = {
            "rolling": "original",
            "dual_roll": "named",
            "bytes_add": "bytes_add",
        }
    else:
        path = REPORT / "prospect" / (key + "/accuracy.csv" if agents else key + ".csv")
        ref = {
            (r["profile"], r["method"], r.get("metric", "end")): r
            for r in csv.DictReader(path.open())
            if r.get("group", "all") == "all"
        }
        mapping = {k: k for k in AGENTS if k != "stream" or agents}
    n = 0
    for r in output:
        i, k, m = r["profile"], r["method"], r["metric"]
        if (
            k not in mapping
            or i not in MODELS
            and not (key.startswith("short_") and k != "dual_roll")
        ):
            continue
        row = ref[str(i), mapping[k], m]
        for field in row.keys() & r.keys() - {"method"}:
            assert str(r[field]) == row[field], (
                key,
                i,
                k,
                m,
                field,
                r[field],
                row[field],
            )
        n += 1
    assert n > 0
    print(key, "rows checked against prior results", n, flush=True)


def compare(key, jobs, score):
    base = reference.BASE / key
    targets = reference.verify(key)
    agents = key in reference.AGENT
    data = reference.raw(key) if agents else None
    masks = {}
    if not agents:
        # verify() already checked the digest and the order of the documents.
        tags = np.array(read(cases.ROOT / key / "groups.json"))
        masks = {tag: tags == tag for tag in sorted(set(tags.tolist()))}
        assert len(masks) == cases.meta()["suites"][key]["groups"]
    methods = AGENTS if agents else TEXT
    meta = {
        "worker": digest(adapt_worker.EXE),
        "reference": digest(reference.PINS),
        "fit": digest(fit.PINS),
        "collection": key,
    }

    def one(i):
        y = targets[i]
        f = base / f"predictions-{i}.json"
        info = dict(meta, profile=i)
        if score:
            path = cases.ROOT / key / "cases.json"
            if agents:
                path = base / f"inputs-{i}.json"
                json_out(
                    path,
                    [
                        [episode, int(count)]
                        for episode, count in zip(data, y[:, 0], strict=True)
                    ],
                )
            counts = {k: call(i, k, path, agents).tolist() for k in methods}
            json_out(f, {"meta": info, "counts": counts})
        stored = read(f)
        assert stored["meta"] == info and set(stored["counts"]) == set(methods)
        rows, parts = [], []
        for k, v in stored["counts"].items():
            x = np.array(v)
            assert x.shape == y.shape and x.min() > 0
            if k in ("regular", "stream"):
                np.testing.assert_array_equal(x, y, err_msg=f"{key}/{i}/{k}")
            if agents and k in ("rolling", "dual_roll", "bytes_add"):
                np.testing.assert_array_equal(x[:, 0], y[:, 0])
            values = ac.comparison(y, x) if agents else {"end": (y, x)}
            for m, (a, b) in values.items():
                rows.append(statistics(key, i, k, m, a, b))
                for tag, mask in masks.items():
                    parts.append(
                        {"group": tag, **statistics(key, i, k, m, a[mask], b[mask])}
                    )
        return rows, parts

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(one, EXACT))
    out = [r for batch, _ in results for r in batch]
    validate_prior(key, agents, out)
    return out, [r for _, batch in results for r in batch]


def examples(jobs):
    """Smoke test known-prefix rolling and one-shot counts via both actual CLIs."""
    binaries = PROJECT / "target/release/examples"
    checks = 0
    for key in cases.FORMATS:
        episodes = reference.raw(key)
        sample = [
            *range(4),
            max(
                range(4, len(episodes)),
                key=lambda j: sum(len(s.encode()) for s in episodes[j]),
            ),
        ]

        def check(i, episodes=episodes, key=key, sample=sample):
            y = reference.labels(key, i)
            rows = read(reference.BASE / key / f"predictions-{i}.json")["counts"]
            pack = fit.pack(i)
            with tempfile.TemporaryDirectory(dir=reference.BASE) as tmp:
                path = Path(tmp) / "prefix"
                for j in sample:
                    first, *chunks = [part.encode() for part in episodes[j]]
                    assert all(x.endswith(b"\n") for x in (first, *chunks))
                    path.write_bytes(first)
                    data = b"".join(chunks)
                    answer = subprocess.check_output(
                        [binaries / "append", pack, path, str(y[j, 0])], input=data
                    )
                    lines = answer.splitlines()[1:]
                    start = 0
                    size = len(first)
                    for chunk, count in zip(
                        [b"", *chunks], rows["dual_roll"][j], strict=True
                    ):
                        size += len(chunk)
                        start += chunk.count(b"\n")
                        assert list(map(int, lines[start].split()[:2])) == [size, count]
                    result = subprocess.check_output(
                        [binaries / "pair128", pack], input=first + data
                    )
                    expected = f"{rows['dual_pair'][j][-1]} estimated raw tokens under {PROFILES[i][0]} "
                    assert result.startswith(expected.encode())
            return len(sample) * (cases.STEPS + 2)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            checks += sum(pool.map(check, EXACT))
    print("verified", checks, "CLI counts for all 19 profiles", flush=True)


def summarize(data):
    out = []
    for key in reference.SUITES:
        if key in reference.AGENT:
            pairs = [
                ("rolling", "dual_roll", "delta"),
                ("rolling", "dual_roll", "end"),
                ("pair", "dual_pair", "end"),
            ]
        else:
            pairs = [("pair", "dual_pair", "end")]
        for left, right, metric in pairs:
            for profiles in (MODELS, reference.EXTRA, EXACT):

                def select(k, key=key, profiles=profiles, metric=metric):
                    result = [
                        r
                        for r in data
                        if r["collection"] == key
                        and r["profile"] in profiles
                        and r["method"] == k
                        and r["metric"] == metric
                    ]
                    assert [r["profile"] for r in result] == list(profiles)
                    return result

                old, new = select(left), select(right)
                worst = max(new, key=lambda r: r["wape_pct"])
                base = {
                    "collection": key,
                    "profiles": len(profiles),
                    "method": right,
                    "metric": metric,
                    "worst_profile": worst["profile"],
                    "worst_wape": worst["wape_pct"],
                    "passed": sum(r["wape_pct"] <= 5 for r in new),
                    "improved": sum(
                        a["abs_error"] > b["abs_error"]
                        for a, b in zip(old, new, strict=True)
                    ),
                    "up025": sum(
                        b["wape_pct"] - a["wape_pct"] > 0.25
                        for a, b in zip(old, new, strict=True)
                    ),
                }
                for prefix, values in (("before", old), ("after", new)):
                    total = sum(r["tokens"] for r in values)
                    error = sum(r["abs_error"] for r in values)
                    base[prefix + "_wape"] = round(100 * error / total, 6)
                    for k in ("under10", "miss512", "severe"):
                        base[prefix + "_" + k] = sum(r[k] for r in values)
                    base[prefix + "_largest"] = max(r["largest_under"] for r in values)
                out.append(base)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report", "examples"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--key", choices=reference.SUITES)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    verify_export()
    fit.check()
    adapt_worker.check()
    assert read(reference.PINS) == reference.meta()
    if args.op == "examples":
        examples(args.jobs)
        raise SystemExit
    groups = (args.key,) if args.key else reference.SUITES
    reports = [compare(k, args.jobs, args.op == "score") for k in groups]
    if not args.key:
        data = [r for batch, _ in reports for r in batch]
        csv_out("accuracy.csv", data, OUTPUT)
        csv_out("summary.csv", summarize(data), OUTPUT)
        csv_out("groups.csv", [r for _, batch in reports for r in batch], OUTPUT)
        print(len(data), "accuracy rows")
