"""Compare broader fits on frozen validation, then evaluate on the FLORES stress test."""

import argparse
import json
from statistics import fmean, median

import numpy as np
from boundary_count import EXACT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import timing
from language_benchmark import (
    DIR,
    JOBS,
    OPS,
    PINNED,
    SOURCE,
    TIMED,
    check_inputs,
    model,
    paths,
    weights,
)
from language_fit import PINNED as AUGMENTED
from panel_benchmark import DEV
from panel_benchmark import path as panel_path
from panel_references import NAMES, PANEL
from panel_report import checksum
from profiles import PROFILES, ROOT
from v2_benchmark import LAB

REPORT = ROOT / "docs/languages.json"
# FLORES uses a different identifier for Central Persian.
ADDED = {
    "ben",
    "fin",
    "heb",
    "ind",
    "mar",
    "nld",
    "pes",
    "pol",
    "por",
    "swe",
    "swh",
    "tam",
    "tel",
    "ukr",
}
FAMILIAR = {
    "arb",
    "zho",
    "deu",
    "ell",
    "eng",
    "fra",
    "hin",
    "jpn",
    "kor",
    "ron",
    "rus",
    "spa",
    "tha",
    "tur",
    "vie",
}


def truth(group):
    if group == "development":
        return np.vstack(
            [np.loadtxt(LAB / n / "labels.tsv", dtype=np.int64) for n in DEV]
        )
    if group == "panel":
        return np.loadtxt(PANEL / "references.tsv", dtype=np.int64)
    check_inputs()
    return np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)


def groups(group):
    if group == "development":
        return {}, None
    if group == "panel":
        meta = [
            row
            for n in NAMES
            for row in json.loads((LAB / n / "groups.json").read_bytes())
        ]
        keys = np.asarray([r[0] for r in meta])
        types = np.asarray([r[1] for r in meta])
        langs = np.asarray([r[2] for r in meta])
        parts = {k: keys == k for k in NAMES}
        parts.update({k: types == k for k in ("passage", "question")})
        parts.update(
            {
                k: langs == k
                for k in ("finnish", "swahili", "bengali", "telugu", "indonesian")
            }
        )
        return parts, None
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    single = np.asarray([row[1] == "single" for row in meta])
    languages = np.asarray([row[2] for row in meta])
    names, indices = np.unique(languages, return_inverse=True)
    assert len(names) == 204
    a = np.asarray([name.split("_")[0] in ADDED for name in names])[indices]
    f = np.asarray([name.split("_")[0] in FAMILIAR for name in names])[indices]
    return {
        "single": single,
        "joined": ~single,
        "added": a,
        "earlier": f,
        "other": ~(a | f),
    }, (names, indices)


def read_predictions(file, methods, sha, files, size):
    log = json.loads(file.with_suffix(".json").read_bytes())
    assert log == {
        "files": files,
        "tables": sha,
        "ops": list(methods),
        "sha256": digest(file),
    }
    pred = np.fromfile(file, "<u4").reshape(len(methods), size)
    assert pred.min() >= 1
    return pred


def load(group, i, sha, files, size):
    pred = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    if group != "flores":
        prior = (
            PANEL / f"dev-{i}.json"
            if group == "development"
            else panel_path(group, i, 0)
        )
        old = json.loads(prior.read_bytes())["counts"]
        for op, row in zip(OPS, pred, strict=True):
            if op in old:
                np.testing.assert_array_equal(row, old[op])
    return pred


def prediction_stats(pred, actual):
    gap = np.abs(pred - actual)
    k = actual >= 20
    hits = (20 * gap[:, k] <= actual[k]).mean(axis=1)
    small = gap[:, ~k].mean(axis=1) if not k.all() else np.full(len(gap), np.nan)
    return {
        "wape": 100 * gap.sum(axis=1) / actual.sum(),
        "within_5_pct_20_plus": 100 * hits,
        "mae_under_20": small,
        "bias_pct": 100 * (pred.sum(axis=1) / actual.sum() - 1),
    }


def evaluate(group, hashes):
    target = truth(group)
    parts, language = groups(group)
    files = {p.name: digest(p) for p in paths(group)}
    verification = (SOURCE, DIR) if group == "flores" else None
    return aggregate(
        group, hashes, files, OPS, load, target, parts, language, verification
    )


def independent_counts(target, source, folder):
    independent = json.loads((folder / "counts.json").read_bytes())
    with (source / "texts.jsonl").open() as raw:
        assert list(map(json.loads, raw)) == json.loads(
            (folder / "inputs.json").read_bytes()
        )
    out = target.copy()
    for i in EXACT:
        original = target[:, i]
        check = independent["checks"][PROFILES[i][0]]
        path = folder / f"truth-{i}.bin"
        assert check["sha256"] == digest(path)
        second = np.fromfile(path, "<u4").astype(np.int64)
        assert check["documents"] == len(original) == len(second)
        assert (second != original).sum() == check["differences"]
        assert np.abs(second - original).sum() == check["absolute_gap"]
        out[:, i] = second
    return out, independent


def aggregate(group, hashes, files, ops, loader, target, parts, language, verification):
    detail = []
    by_part = {k: [] for k in parts}
    all_lang = []
    if verification:
        target, independent = independent_counts(target, *verification)
    for i in EXACT:
        t = target[:, i]
        pred = loader(group, i, hashes[i], files, len(t))
        detail.append(prediction_stats(pred, t))
        gap = np.abs(pred - t)
        for k, mask in parts.items():
            assert mask.any(), k
            by_part[k].append(100 * gap[:, mask].sum(axis=1) / t[mask].sum())
        if language:
            names, index = language
            denom = np.bincount(index, t)
            assert denom.min() > 0
            all_lang.append(
                np.asarray([100 * np.bincount(index, g) / denom for g in gap])
            )
    out = {"documents": len(target), "inputs": files, "methods": {}, "groups": {}}
    for j, op in enumerate(ops):
        row = {
            k: round(fmean(float(d[k][j]) for d in detail), 4)
            for k in detail[0]
            if all(np.isfinite(d[k][j]) for d in detail)
        }
        row["families_under_5"] = sum(int(d["wape"][j] <= 5) for d in detail)
        row["max_wape"] = round(max(float(d["wape"][j]) for d in detail), 4)
        out["methods"][op] = row
    for k, results in by_part.items():
        out["groups"][k] = {
            "documents": int(parts[k].sum()),
            "wape": dict(
                zip(ops, np.mean(results, axis=0).round(4).tolist(), strict=True)
            ),
        }
    out["families"] = {
        PROFILES[i][0]: dict(zip(ops, r["wape"].round(4).tolist(), strict=True))
        for i, r in zip(EXACT, detail, strict=True)
    }
    if language:
        scores = np.mean(all_lang, axis=0)
        out["column_names"] = names.tolist()
        out["columns"] = {}
        for j, op in enumerate(ops):
            z = scores[j]
            out["columns"][op] = {
                "wape_by_column": z.round(4).tolist(),
                "median": round(float(np.median(z)), 4),
                "under_5": int((z <= 5).sum()),
                "under_10": int((z <= 10).sum()),
                "worst_columns": [str(names[k]) for k in np.argsort(z)[-5:][::-1]],
                "macro_wape": round(float(z.mean()), 4),
            }
    if verification:
        out["independent"] = independent
    return out


def performance(group, i, sha):
    files = {p.name: digest(p) for p in paths(group)}
    runs = []
    for index in range(PROCESSES):
        r = json.loads((DIR / f"meter-{group}-{i}-{index}.json").read_bytes())
        validate(r, group, model(i), index, files, sha, TIMED)
        if runs:
            assert runs[0]["counts"] == r["counts"]
        runs.append(r)
    baseline = json.loads(panel_path(group, i, 0).read_bytes())["counts"]
    if group == "panel":
        predictions = load(group, i, sha, files, len(baseline["regular"]))
    count = runs[0]["counts"]
    rows = {}
    t = np.array(baseline["regular"])
    for op in TIMED:
        if op in baseline:
            assert baseline[op] == count[op]
        if group == "panel":
            np.testing.assert_array_equal(predictions[OPS.index(op)], count[op])
        row = timing(runs, op, len(t), int(t.sum()))
        row["wape"] = round(float(100 * np.abs(t - count[op]).sum() / t.sum()), 4)
        rows[op] = row
    return rows


def report(validate_only):
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "extra": AUGMENTED,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(d) for i, d in hashes.items()
        },
    }
    for group in (
        ("development", "panel")
        if validate_only
        else ("development", "panel", "flores")
    ):
        results = evaluate(group, hashes)
        data[group] = results
        print(group, "documents", results["documents"], flush=True)
        for op in OPS:
            s = results["methods"][op]
            print(
                op,
                s["wape"],
                s["within_5_pct_20_plus"],
                s["mae_under_20"],
                s["max_wape"],
                flush=True,
            )
    if validate_only:
        return data
    data["test_digests"] = PINNED
    timings = {g + "-" + PROFILES[i][0]: performance(g, i, hashes[i]) for g, i in JOBS}
    data["timings"] = timings
    data["timing_protocol"] = {
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
    }
    data["median_panel"] = {
        op: {
            k: round(
                median(
                    row[op][k]
                    for name, row in timings.items()
                    if name.startswith("panel-")
                ),
                6,
            )
            for k in ("ns", "uJ")
        }
        for op in TIMED
    }
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--validation", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    export(
        DIR / "validation.json" if args.validation else REPORT,
        report(args.validation),
        args.check,
    )
