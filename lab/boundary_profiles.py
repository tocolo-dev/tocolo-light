"""Check how the frozen scoring rules transfer to exact local tokenizer families."""

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from boundary_benchmark import files
from boundary_fit import (
    FIT,
    INPUTS,
    LAB,
    MODELS,
    fit,
    model_data,
    pack_trigrams,
    write,
)
from boundary_labels import OUT, PROFILES_USED, SUITES
from boundary_report import export
from energy import digest, private_crate
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import BENCH, FRESH, SIZES, STRUCTURED, inputs, native

DIR = OUT / "profiles"
EXACT = tuple(i for i, p in enumerate(PROFILES) if p[2] == "exact")
OTHER = tuple(i for i in EXACT if i not in PROFILES_USED)
REPORT = ROOT / "docs/boundary-profiles.json"
TABLES = ("direct8", "paired", "corrected8")
COLUMNS = (
    "fast",
    "balanced",
    *TABLES,
    "switch512",
    "direct_auto",
    "corrected_auto",
    "corrected8k",
)


def build():
    folder = DIR / "native"
    return native(
        False,
        folder=folder,
        light=private_crate(folder, boundary=True),
        source="boundary_families.rs",
    )


def verify(mask, lengths, y):
    # 2 marks every byte of a text without a complete source partition.
    # Never use partial boundaries or normalize the underlying text.
    if len(mask) != lengths.sum() or mask.max() > 2:
        raise ValueError("Invalid byte mask")
    offsets = lengths.cumsum() - lengths
    covered = mask[offsets] == 1
    sums = np.add.reduceat(mask, offsets)
    for cond in (
        np.all(mask[offsets] >= 1),
        np.all(sums[~covered] == 2 * lengths[~covered]),
        np.array_equal(sums[covered], y[covered]),
        np.all(np.maximum.reduceat(mask, offsets)[covered] == 1),
    ):
        if not cond:
            raise ValueError("Span counts disagree with the calibration reference")
    return covered


def spans():
    exe = build()
    texts, y, _ = model_data()
    lengths = np.array(list(map(len, texts)))
    log = [
        row.split("\t")[-1] for row in (FIT / "methods.tsv").read_text().splitlines()
    ]
    summary = {}
    for i in EXACT:
        family, model, _ = PROFILES[i]
        path = DIR / f"{family}.starts"
        with path.open("wb") as out:
            result = subprocess.run(
                [
                    exe,
                    "spans",
                    model,
                    ROOT / "target/assets",
                    FIT / "texts.jsonl",
                    LAB / "formats/texts.jsonl",
                ],
                stdout=out,
                stderr=subprocess.PIPE,
                check=False,
            )
        if result.returncode or result.stderr.decode().strip() != log[i]:
            raise ValueError((family, result.stderr.decode()[:512], log[i]))
        mask = np.fromfile(path, dtype=np.uint8)
        valid = verify(mask, lengths, y[:, i])
        summary[family] = {
            "covered": int(valid.sum()),
            "total": len(texts),
            "sha256": digest(path),
        }
        if i in PROFILES_USED:
            sizes = np.concatenate(
                [
                    np.fromfile(OUT / f"{s}-{family}.lengths", "u1")
                    for s in ("fit", "formats")
                ]
            )
            idx = sizes.cumsum() - sizes
            assert valid.all() and mask[idx].sum() == len(idx)
        print(family, int(valid.sum()), "of", len(texts), flush=True)
    (DIR / "coverage.json").write_text(json.dumps(summary, indent=2))


VARIANTS = ("direct", "paired", "corrected")


def fit_others(check=False, only=None):
    texts, truth, weights = model_data()
    coverage = json.loads((DIR / "coverage.json").read_bytes())

    def masks(i, lengths, y):
        family = PROFILES[i][0]
        path = DIR / f"{family}.starts"
        if digest(path) != coverage[family]["sha256"]:
            raise ValueError(f"Changed mask for {family}")
        mask = np.fromfile(path, dtype=np.uint8)
        valid = verify(mask, lengths, y)
        starts = np.zeros(len(mask) + 1, dtype=np.float32)
        starts[:-1] = mask
        return starts, valid

    for name in VARIANTS:
        if only and only != name:
            continue
        model = MODELS[name]
        print(name, model, flush=True)
        raw = fit(model, texts, truth[:, OTHER].copy(), weights, OTHER, masks)
        for i, blob in zip(OTHER, raw, strict=True):
            family = PROFILES[i][0]
            if model.triple:
                write(name + "8", family, pack_trigrams(blob), check)
            else:
                write(name, family, blob, check)


def summarize(exe, group, suites):
    paths = files(group, "gpt-4o")
    hashes = {p.name: digest(p) for p in paths}
    prior = json.loads((ROOT / "docs/boundaries.json").read_bytes())["groups"]
    public = json.loads((ROOT / "docs/v2.json").read_bytes())["fresh_pooled"]
    assert hashes == prior[f"{group}-gpt-4o"]["files"]
    lengths, labels, sections = [], [], {}
    for name, path in zip(suites, paths, strict=True):
        d = LAB / name
        with (d / "texts.jsonl").open() as lines:
            texts = list(map(json.loads, lines))
        assert texts == json.loads(path.read_bytes())
        assert digest(d / "methods.tsv") == INPUTS["methods.tsv"]
        y = np.loadtxt(d / "labels.tsv", dtype=np.int64, ndmin=2)
        assert y.shape == (len(texts), len(PROFILES))
        labels.append(y)
        lo = len(lengths)
        lengths.extend(len(s.encode()) for s in texts)
        sections[name] = slice(lo, len(lengths))
    truth = np.vstack(labels)
    n = np.asarray(lengths)[:, None]
    profiles = {}
    misses = []
    total = 0
    sources = {key: [] for key in sections}
    for i in EXACT:
        family, model, _ = PROFILES[i]
        data = subprocess.check_output([exe, "score", model, OUT, *paths])
        values = (
            np.frombuffer(data, "<u8").reshape(len(n), len(COLUMNS)).astype(np.int64)
        )
        assert np.all((np.minimum(n, 1) <= values) & (values <= n))
        y = truth[:, i]
        err = np.abs(values - y[:, None])
        tokens = int(y.sum())
        total += tokens
        misses.append(err.sum(axis=0))
        rates = (100 * misses[-1] / tokens).round(4).tolist()
        if i in PROFILES_USED:
            rows = prior[f"{group}-{model}"]["methods"]
            for k, value in zip(COLUMNS, rates, strict=True):
                if k in rows:
                    assert value == rows[k]["wape"]
        if i == 0:
            sample = json.loads((ROOT / "docs/boundary-sampling.json").read_bytes())
            rows = sample["groups"][group]["methods"]
            for k, value in zip(COLUMNS, rates, strict=True):
                if k in rows:
                    assert value == rows[k]["wape"]
        if group == "mix":
            assert rates[:2] == public["profile_wape"][family][4:6]
        profiles[family] = {"tokens": tokens, "wape": rates}
        for name, part in sections.items():
            sources[name].append(err[part].sum(axis=0))

    def compare(rows, tokens):
        rows = np.stack(rows)
        return {
            "tokens": int(tokens),
            "pooled_wape": (100 * rows.sum(axis=0) / tokens).round(4).tolist(),
            "better_than_fast": (rows < rows[:, 0:1]).sum(axis=0).tolist(),
            "better_than_balanced": (rows < rows[:, 1:2]).sum(axis=0).tolist(),
        }

    return {
        "texts": len(n),
        "files": hashes,
        "labels_sha256": {k: digest(LAB / k / "labels.tsv") for k in suites},
        **compare(misses, total),
        "profiles": profiles,
        "by_source": {
            name: compare(sources[name], truth[part, :][:, EXACT].sum())
            for name, part in sections.items()
        },
    }


def validation(exe):
    """Replay the older format and English size tests with the exact same inputs."""
    old = {}
    for task in ("structured", "parallel"):
        with (BENCH / f"{task}-o200k-0.jsonl").open() as stream:
            for item in map(json.loads, stream):
                old[Path(item["file"]).stem] = item["counts"]
    results = {}
    for path in inputs(STRUCTURED + tuple(f"t{n}" for n in SIZES)):
        labels = json.loads(path.with_suffix(".counts").read_bytes())
        baseline = old[path.stem]
        assert labels == baseline["regular"]
        data = subprocess.check_output([exe, "score", "gpt-4o", OUT, path])
        values = (
            np.frombuffer(data, "<u8")
            .reshape(len(labels), len(COLUMNS))
            .astype(np.int64)
        )
        for i, key in enumerate(COLUMNS[:2]):
            assert values[:, i].tolist() == baseline[key]
        delta = values - np.asarray(labels)[:, None]
        results[path.stem] = {
            "sha256": digest(path),
            "texts": len(labels),
            "tokens": sum(labels),
            "wape": (100 * np.abs(delta).sum(axis=0) / sum(labels)).round(4).tolist(),
            "bias_pct": (100 * delta.sum(axis=0) / sum(labels)).round(4).tolist(),
        }
    return results


def report(check):
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    exe = build()
    coverage = json.loads((DIR / "coverage.json").read_bytes())
    assert len(coverage) == len(EXACT)
    for i in EXACT:
        family = PROFILES[i][0]
        assert digest(DIR / f"{family}.starts") == coverage[family]["sha256"]
    tables = {
        path.name: digest(path)
        for i in EXACT
        for name in TABLES
        for path in [OUT / f"{name}-{PROFILES[i][0]}.bin"]
    }
    for name, value in json.loads((ROOT / "docs/boundaries.json").read_bytes())[
        "table_sha256"
    ].items():
        if name in tables:
            assert value == tables[name]
    result = {
        "reference": BASE,
        "columns": COLUMNS,
        "calibration_spans": coverage,
        "table_sha256": tables,
        "new": summarize(exe, "new", SUITES),
        "mix": summarize(exe, "mix", FRESH),
        "validation_o200k": validation(exe),
    }
    export(REPORT, result, check)


def count(family):
    model = next(PROFILES[i][1] for i in EXACT if PROFILES[i][0] == family)
    for name in TABLES:
        if not (OUT / f"{name}-{family}.bin").is_file():
            raise SystemExit(f"Stage the experimental tables for {family} first")
    exe = build()
    text = sys.stdin.buffer.read()
    text.decode("utf-8")
    data = subprocess.check_output([exe, "score", model, OUT, "-"], input=text)
    estimates = dict(
        zip(COLUMNS, struct.unpack(f"<{len(COLUMNS)}Q", data), strict=True)
    )
    print(json.dumps({"family": family, "bytes": len(text), "estimates": estimates}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("spans", "fit", "report", "count"))
    cli.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--only", choices=VARIANTS)
    args = cli.parse_args()
    for task in args.tasks:
        if task == "spans":
            spans()
        elif task == "fit":
            fit_others(args.check, args.only)
        elif task == "count":
            count(args.family)
        else:
            report(args.check)
