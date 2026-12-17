"""Audit the frozen language fits and compare warm CPU cost with the reference."""

import argparse
import json
from statistics import median

import language_benchmark as previous
import language_report as earlier
import numpy as np
from boundary_count import EXACT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import timing
from panel_benchmark import DEV, LONG
from panel_benchmark import path as panel_path
from panel_references import model
from panel_report import checksum
from profiles import PROFILES, ROOT
from v2_benchmark import LAB
from world_benchmark import (
    DIR,
    FULL,
    OPS,
    PINNED,
    SOURCE,
    TEST,
    TIMED,
    TRIALS,
    paths,
    runfile,
    sample,
    weights,
)
from world_fit import WIKI

REPORT = ROOT / "docs/world.json"
VALIDATION = DIR / "validation.json"
OLD = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "wide_stride",
    "dual_direct",
    "dual_corrected",
)


def load(group, i, sha, files, size):
    raw = DIR / f"{group}-{i}.bin"
    pred = earlier.read_predictions(raw, OPS, sha, files, size)
    if group != "paragraphs":
        old = earlier.load(group, i, previous.weights(i), files, size)
        for op in OLD:
            np.testing.assert_array_equal(
                pred[OPS.index(op)], old[previous.OPS.index(op)]
            )
    return pred


def inputs(group):
    if group == "paragraphs":
        previous.check_inputs(SOURCE, PINNED)
        meta = json.loads((SOURCE / "groups.json").read_bytes())
        names, index = np.unique([v[2] for v in meta], return_inverse=True)
        assert len(names) == 235
        target = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        with (SOURCE / "texts.jsonl").open() as f:
            n = np.asarray([len(json.loads(x).encode()) for x in f])
        assert len(target) == len(meta) == len(n)
        parts = {
            "up_to_240": n <= 240,
            "241_to_512": (n > 240) & (n <= 512),
            "513_to_1024": (n > 512) & (n <= 1024),
            "over_1024": n > 1024,
        }
        return target, parts, (names, index), (SOURCE, DIR)
    target = earlier.truth(group)
    parts, language = earlier.groups(group)
    if group == "development":
        names = np.asarray(
            [
                name
                for name in DEV
                for _ in json.loads((LAB / name / "groups.json").read_bytes())
            ]
        )
        assert len(names) == len(target)
        parts = {k: names == k for k in DEV}
    verify = (previous.SOURCE, previous.DIR) if group == "flores" else None
    return target, parts, language, verify


def evaluate(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    results = earlier.aggregate(group, hashes, files, OPS, load, *inputs(group))
    print(group, results["documents"], flush=True)
    for name, m in results["methods"].items():
        print(name, m["wape"], m["max_wape"], m["within_5_pct_20_plus"], flush=True)
    return results


def paragraph_checks(hashes):
    """Keep each language intact when resampling and keep all paired results."""
    groups = json.loads((SOURCE / "groups.json").read_bytes())
    names, index = np.unique([v[2] for v in groups], return_inverse=True)
    ops = (
        "bytes4",
        "dual_corrected",
        "stride_768",
        "stride",
        "direct",
        "corrected",
        "overlap_short",
        "overlap",
    )
    files = {"inputs.json": digest(DIR / "inputs.json")}
    totals, gaps = [], []
    tails = {op: [] for op in ops}
    for i in EXACT:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        rows = earlier.read_predictions(
            DIR / f"paragraphs-{i}.bin", OPS, hashes[i], files, len(y)
        )
        totals.append(np.bincount(index, y))
        gaps.append([])
        mask = y >= 20
        for op in ops:
            diff = rows[OPS.index(op)] - y
            absdiff = np.abs(diff)
            gaps[-1].append(np.bincount(index, absdiff))
            ratios = absdiff[mask] / y[mask]
            tails[op].append(
                (
                    np.quantile(ratios, 0.90, method="higher"),
                    np.quantile(ratios, 0.99, method="higher"),
                    np.mean(10 * diff[mask] < -y[mask]),
                    np.max(ratios),
                )
            )
    samples = 4000
    rng = np.random.default_rng(76826)
    idx = rng.integers(0, len(names), size=(samples, len(names)))
    counts = np.zeros_like(idx, dtype=np.float64)
    np.add.at(counts, (np.arange(samples)[:, None], idx), 1)
    denom = np.asarray(totals)
    sums = np.asarray(gaps)
    scores = (sums.reshape(-1, len(names)) @ counts.T).reshape(
        len(EXACT), len(ops), samples
    )
    wape = (100 * scores / (denom @ counts.T)[:, None, :]).mean(axis=0)
    raw = (100 * sums.sum(axis=2) / denom.sum(axis=1)[:, None]).mean(axis=0)
    detail = {}
    for j, op in enumerate(ops):
        t = np.asarray(tails[op]) * 100
        delta = wape[j] - wape[ops.index("corrected")]
        detail[op] = {
            "wape": round(float(raw[j]), 4),
            "wape_p025_p975": np.quantile(wape[j], [0.025, 0.975]).round(4).tolist(),
            "gap_vs_corrected_p025_p975": np.quantile(delta, [0.025, 0.975])
            .round(4)
            .tolist(),
            "mean_family_p90_pct": round(float(t[:, 0].mean()), 4),
            "mean_family_p99_pct": round(float(t[:, 1].mean()), 4),
            "under_by_over_10_pct": round(float(t[:, 2].mean()), 4),
            "worst_pct": round(float(t[:, 3].max()), 4),
        }
    return {"languages": len(names), "resamples": samples, "methods": detail}


def performance(group, i, sha, order):
    files = {p.name: digest(p) for p in paths(group)}
    ops = TIMED if group == "timing" else FULL
    runs = []
    for index in range(PROCESSES):
        run = json.loads(runfile(group, i, index).read_bytes())
        validate(run, group, "exact:" + model(i), index, files, sha, ops)
        if runs:
            assert runs[0]["counts"] == run["counts"]
            assert runs[0]["executable"] == run["executable"]
        runs.append(run)
    predictions = runs[0]["counts"]
    regular = np.asarray(predictions["regular"], dtype=np.int64)
    if group == "timing":
        corpus = "paragraphs"
        truth = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        np.testing.assert_array_equal(regular, truth[order])
    else:
        corpus = group
        truth = regular
        if group == "panel" or i in LONG:
            old = json.loads(panel_path(group, i, 0).read_bytes())["counts"]
            assert old["regular"] == predictions["regular"]
            assert old["sampled"] == predictions["sampled"]
    if group != "128000":
        original = {p.name: digest(p) for p in paths(corpus)}
        expected = earlier.read_predictions(
            DIR / f"{corpus}-{i}.bin", OPS, sha, original, len(truth)
        )
        for op in ops:
            if op not in OPS:
                continue
            counts = expected[OPS.index(op)]
            np.testing.assert_array_equal(
                predictions[op], counts[order] if group == "timing" else counts
            )
    rows = {}
    for op in ops:
        v = timing(runs, op, len(regular), int(regular.sum()))
        v["wape"] = round(
            float(100 * np.abs(regular - predictions[op]).sum() / regular.sum()), 4
        )
        rows[op] = v
    return {
        "executable": runs[0]["executable"],
        "files": files,
        "documents": len(regular),
        "methods": rows,
    }


def summary(runs):
    out = {}
    for key in runs[0]["methods"]:
        times = [r["methods"][key] for r in runs]
        speed = [
            r["methods"]["regular"]["ns"] / t["ns"]
            for r, t in zip(runs, times, strict=True)
        ]
        savings = [
            r["methods"]["regular"]["uJ"] / t["uJ"]
            for r, t in zip(runs, times, strict=True)
        ]
        out[key] = {
            "median_ns": round(median(t["ns"] for t in times), 5),
            "median_uJ": round(median(t["uJ"] for t in times), 7),
            "median_speedup": round(median(speed), 2),
            "min_speedup": round(min(speed), 2),
            "median_cpu_energy_ratio": round(median(savings), 2),
            "min_cpu_energy_ratio": round(min(savings), 2),
        }
    return out


def report(stage):
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "extra": WIKI.digests,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(d) for i, d in hashes.items()
        },
    }
    for group in ("development", "panel", "flores"):
        data[group] = evaluate(group, hashes)
    if stage == "validation":
        return data
    assert data == json.loads(VALIDATION.read_bytes())
    data["paragraphs"] = evaluate("paragraphs", hashes)
    data["test_digests"] = PINNED
    data["checks"] = paragraph_checks(hashes)
    for k, v in data["checks"]["methods"].items():
        assert v["wape"] == data["paragraphs"]["methods"][k]["wape"]
    if stage == "accuracy":
        return data
    order = sample()
    raw = json.loads((DIR / "inputs.json").read_bytes())
    assert [raw[j] for j in order] == json.loads((DIR / "timing.json").read_bytes())
    data["timing_protocol"] = {
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
    }
    timings = {}
    for group, i in TRIALS + TEST:
        timings.setdefault(group, {})[PROFILES[i][0]] = performance(
            group, i, hashes[i], order
        )
    assert len({row["executable"] for v in timings.values() for row in v.values()}) == 1
    data["timings"] = timings
    data["summaries"] = {k: summary(list(v.values())) for k, v in timings.items()}
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "accuracy", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    output = {
        "validation": VALIDATION,
        "accuracy": DIR / "accuracy.json",
        "report": REPORT,
    }
    export(output[args.stage], report(args.stage), args.check)
