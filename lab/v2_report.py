"""Verify every paired run and write only aggregate v2 statistics and hashes."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path
from statistics import median

import numpy as np
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import (
    BENCH,
    FRESH,
    LAB,
    MIXED_SIZES,
    PROCESSES,
    TRIALS,
    VALIDATION,
    path,
    suites,
)

EXACT = [i for i, p in enumerate(PROFILES) if p[2] == "exact"]
LIGHT = ("v1", "tiny", "fast", "balanced", "full")
COLUMNS = ("bytes4", "chars4") + LIGHT
REPORT = ROOT / "docs/v2.json"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def load(name):
    d = path(name)
    with (d / "texts.jsonl").open() as f:
        texts = list(map(json.loads, f))
    y = np.loadtxt(d / "labels.tsv", dtype=np.int64, ndmin=2)
    assert y.shape == (len(texts), len(PROFILES))
    assert (d / "methods.tsv").read_bytes() == (LAB / "fit/methods.tsv").read_bytes()
    p = np.fromfile(d / "v2-predictions.bin", "<u8").astype(np.int64)
    p = p.reshape(len(texts), len(LIGHT), len(PROFILES))
    byte_lengths = np.array([len(s.encode()) for s in texts])
    chars = np.array([len(s) for s in texts])
    pred = np.empty((len(y), len(COLUMNS), len(PROFILES)), dtype=np.int64)
    pred[:, 0] = (byte_lengths[:, None] + 3) // 4
    pred[:, 1] = (chars[:, None] + 3) // 4
    pred[:, 2:] = p
    lengths = byte_lengths[:, None, None]
    assert np.all((p >= np.minimum(lengths, 1)) & (p <= lengths))
    groups = np.array(json.loads((d / "groups.json").read_bytes()), dtype=object)
    return y, pred, byte_lengths, groups


def pct(diff, y):
    return round(100 * float(np.abs(diff).sum()) / int(y.sum()), 4)


def detail(pred, truth):
    """Summaries always use the full split unless a token cutoff is stated."""
    e = pred - truth
    long = truth >= 20
    short = ~long
    result = {
        "wape": pct(e, truth),
        "mean_absolute_tokens": round(float(np.abs(e).mean()), 4),
        "bias_percent": round(100 * int(e.sum()) / int(truth.sum()), 4),
        "short_count": int(short.sum()),
        "count_20_plus": int(long.sum()),
        "within_5_percent": round(100 * float((20 * np.abs(e) <= truth).mean()), 3),
    }
    if short.any():
        result["mae_under_20"] = round(float(np.abs(e[short]).mean()), 4)
    if long.any():
        err = 100 * np.abs(e[long]) / truth[long]
        result["p50_p90_p99_20_plus"] = (
            np.percentile(err, [50, 90, 99]).round(3).tolist()
        )
        result["within_5_percent_20_plus"] = round(float((err <= 5).mean()) * 100, 3)
        result["under_by_over_10_percent_20_plus"] = round(
            100 * float((-10 * e[long] > truth[long]).mean()), 3
        )
    return result


def accuracy(y, pred):
    errors = np.abs(pred - y[:, None, :]).sum(axis=0)
    scores = (100 * errors / y.sum(axis=0)).T
    aggregate = 100 * errors[:, EXACT].sum(axis=1) / y[:, EXACT].sum()
    return {
        "texts": len(y),
        "tokens_o200k": int(y[:, 0].sum()),
        "tokens_19_exact": int(y[:, EXACT].sum()),
        "profile_wape": {
            p[0]: row.round(4).tolist() for p, row in zip(PROFILES, scores, strict=True)
        },
        "pooled_19_exact_wape": dict(
            zip(COLUMNS, aggregate.round(4).tolist(), strict=True)
        ),
        "profiles_beating_v1": {
            k: int((scores[EXACT, j] < scores[EXACT, COLUMNS.index("v1")]).sum())
            for j, k in enumerate(COLUMNS)
        },
        "o200k": {k: detail(pred[:, j, 0], y[:, 0]) for j, k in enumerate(COLUMNS)},
    }


def describe(name, values):
    y, p, byte_lengths, groups = values
    result = accuracy(y, p)
    result["bytes"] = int(byte_lengths.sum())
    result["hashes"] = {
        f: digest(path(name) / f) for f in ("texts.jsonl", "labels.tsv", "groups.json")
    }
    if name in FRESH:
        result["exclusions"] = json.loads((path(name) / "excluded.json").read_bytes())
        subgroups = {}
        for col in (1, 2):
            for group in np.unique(groups[:, col]):
                rows = groups[:, col] == group
                subset = accuracy(y[rows], p[rows])
                subgroups[group] = {
                    "texts": int(rows.sum()),
                    "o200k": subset["profile_wape"]["o200k"],
                    "pooled_19_exact_wape": subset["pooled_19_exact_wape"],
                }
        result["groups"] = subgroups
    return result


def processes(kind, family, names):
    for iteration in range(PROCESSES):
        file = BENCH / f"{kind}-{family}-{iteration}.jsonl"
        with file.open() as f:
            rows = list(map(json.loads, f))
        by_name = {Path(row["file"]).stem: row for row in rows}
        assert set(by_name) == set(names) and len(rows) == len(names)
        yield by_name


def timing(kind, profile, name, runs, datasets):
    family, model, _ = PROFILES[profile]
    row = runs[0]
    for other in runs:
        assert other["profile"] == model
        for key in ("bytes", "method", "counts", "fallbacks", "payload"):
            if other.get(key) != row.get(key):
                raise ValueError(f"Changed {key} in {kind}/{family}/{name}")
        assert all(len(ts) == TRIALS and min(ts) > 0 for ts in other["times"].values())
    if name in datasets:
        y, p, sizes, _ = datasets[name]
        expected = {k: p[:, j, profile] for j, k in enumerate(COLUMNS)}
        truth = y[:, profile]
    else:
        truth = np.array(json.loads((LAB / f"sizes/{name}.counts").read_bytes()))
        texts = json.loads((LAB / f"sizes/{name}.json").read_bytes())
        sizes = np.array([len(t.encode()) for t in texts])
        assert profile == 0 and len(truth) == len(texts)
        expected = {
            "bytes4": (sizes + 3) // 4,
            "chars4": np.array([(len(t) + 3) // 4 for t in texts]),
        }
    assert int(sizes.sum()) == row["bytes"]
    scores = {}
    for method, raw in row["counts"].items():
        counts = np.array(raw)
        assert counts.shape == truth.shape
        if method == "regular" and not np.array_equal(counts, truth):
            raise ValueError(f"Regular reference mismatch in {family}/{name}")
        if method in expected and not np.array_equal(counts, expected[method]):
            raise ValueError(f"Incorrect {family}/{method} results for {name}")
        elapsed = [median(r["times"][method]) for r in runs]
        scores[method] = {
            "ns": round(median(elapsed), 3),
            "process_medians_ns": [round(t, 3) for t in elapsed],
            "wape": pct(counts - truth, truth),
        }
        if kind in ("mixed", "structured"):
            errors = 100 * abs(counts - truth) / truth
            scores[method]["p90_pct"] = round(float(np.percentile(errors, 90)), 4)
            scores[method]["worst_pct"] = round(float(errors.max()), 4)
            scores[method]["within_5_count"] = int((errors <= 5).sum())
    result = {
        "texts": len(truth),
        "tokens": int(truth.sum()),
        "bytes": int(sizes.sum()),
        "method": row["method"],
        "operations": scores,
    }
    if kind in ("mixed", "structured"):
        result["token_range"] = [int(truth.min()), int(truth.max())]
        result["input_sha256"] = digest(LAB / f"sizes/{name}.json")
    if kind == "node":
        if name in datasets:
            ours = abs(expected["balanced"] - truth)
            peer = abs(np.array(row["counts"]["tokenx"]) - truth)
            result["balanced_wins_ties_losses"] = [
                int(w.sum()) for w in (ours < peer, ours == peer, ours > peer)
            ]
    else:
        result["regular_fallbacks"] = row["fallbacks"]
        result["balanced_sampled_inputs"] = int(
            (np.array(row["payload"]) < sizes).sum()
        )
        result["balanced_payload_bytes"] = int(sum(row["payload"]))
        assert row["fallbacks"] <= len(truth)
        if row["fallbacks"] == len(truth):
            assert scores["sampled"]["wape"] == 0.0
    return result


def layout_sensitivity(rows):
    """Compare changes in signed relative error across paired layouts."""
    results = {}
    for length in MIXED_SIZES:
        a, b = rows[f"grouped{length}"], rows[f"interleaved{length}"]
        assert a["bytes"] == b["bytes"]
        y, z = (np.array(r["counts"]["regular"]) for r in (a, b))
        changes = {}
        for method in a["counts"]:
            x = np.array(a["counts"][method]) / y
            w = np.array(b["counts"][method]) / z
            delta = 100 * np.abs(x - w)
            changes[method] = {
                "median_pp": round(float(np.median(delta)), 4),
                "max_pp": round(float(delta.max()), 4),
            }
        results[str(length)] = changes
    return results


def call_mix(kind, times, batch, truth):
    """Pool errors from raw counts and weight each suite's time by calls."""
    output = {}
    for method in times[FRESH[0]]["operations"]:
        counts = np.concatenate([batch[n]["counts"][method] for n in FRESH])
        total_ns = sum(
            times[n]["texts"] * times[n]["operations"][method]["ns"] for n in FRESH
        )
        output[method] = {
            "runtime": "node" if kind == "node" else "rust",
            "ns": round(total_ns / len(truth), 3),
            "wape": pct(counts - truth, truth),
        }
    return output


def report():
    data = {k: load(k) for k in FRESH + VALIDATION}
    accuracy_sets = {n: describe(n, v) for n, v in data.items()}
    truth = np.concatenate([data[k][0] for k in FRESH])
    pred = np.concatenate([data[k][1] for k in FRESH])
    times = {}
    mix = {}
    for kind in ("parallel", "serial", "node", "mixed", "structured"):
        times[kind] = {}
        for i, names in suites(kind):
            family = PROFILES[i][0]
            repetitions = list(processes(kind, family, names))
            times[kind][family] = {
                name: timing(kind, i, name, [r[name] for r in repetitions], data)
                for name in names
            }
            if kind == "mixed":
                sensitivity = layout_sensitivity(repetitions[0])
            if i == 0 and kind in ("node", "parallel"):
                mix.update(
                    call_mix(kind, times[kind][family], repetitions[0], truth[:, 0])
                )
    for value in mix.values():
        value["speedup_vs_regular"] = round(mix["regular"]["ns"] / value["ns"], 3)
        value["time_vs_chars4"] = round(value["ns"] / mix["chars4"]["ns"], 3)
    for j, key in enumerate(COLUMNS):
        assert mix[key]["wape"] == pct(pred[:, j, 0] - truth[:, 0], truth[:, 0])
    return {
        "reference": BASE,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "tokenx": "2.2.1",
        "trials_per_process": TRIALS,
        "processes": PROCESSES,
        "method": "tocolo-light-v2",
        "sources": {
            p.relative_to(ROOT).as_posix(): digest(p)
            for p in sorted((ROOT / "src/v2").glob("*.rs"))
        },
        "tables": {p.name: digest(p) for p in sorted((ROOT / "src/v2").glob("*.bin"))},
        "training": {
            folder: {
                f: digest(LAB / folder / f)
                for f in ("texts.jsonl", "labels.tsv", "methods.tsv")
            }
            for folder in ("fit", "formats", "runs")
        },
        "profile_wape_columns": COLUMNS,
        "profiles": PROFILES,
        "fresh": FRESH,
        "development": VALIDATION,
        "fresh_pooled": accuracy(truth, pred),
        "fresh_o200k_call_mix": mix,
        "accuracy": accuracy_sets,
        "layout_sensitivity": sensitivity,
        "warm_timings": times,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = report()
    # Keep vectors on one line so per-family comparisons stay readable.
    raw = json.dumps(result, indent=2, allow_nan=False)
    raw = re.sub(
        r"\[\s*(?:[\d.]+,\s*)+[\d.]+\s*\]",
        lambda m: json.dumps(json.loads(m.group())),
        raw,
    )
    if args.check:
        if REPORT.read_text() != raw + "\n":
            raise SystemExit("v2 report mismatch")
    else:
        REPORT.write_text(raw + "\n")
    print("Pooled exact profiles", result["fresh_pooled"]["pooled_19_exact_wape"])
    print("Pooled o200k", result["fresh_pooled"]["o200k"]["balanced"])
