"""Check raw counts and worst errors by type and locale after augmentation."""

import argparse
import functools
import json
import unicodedata

import language_report as score
import numpy as np
import piece_benchmark as earlier
import piece_report
import world_benchmark as world
from boundary_count import EXACT
from boundary_report import export, validate
from command_benchmark import (
    CUTOFFS,
    DIR,
    NFC,
    OLD,
    OPS,
    TEST,
    TRIALS,
    VALIDATE,
    paths,
    runfile,
    timed,
    weights,
)
from command_references import PINNED, SOURCE
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import timing
from language_benchmark import check_inputs
from panel_references import model
from panel_report import checksum
from piece_references import SOURCE as REQUESTS
from profiles import PROFILES, ROOT
from world_report import summary

REPORT = ROOT / "docs/commands.json"
FROZEN = DIR / "validation.json"


@functools.lru_cache(maxsize=1)
def sizes(group):
    return np.array(
        [len(s.encode()) for p in paths(group) for s in json.loads(p.read_bytes())]
    )


def load(group, i, sha, files, size):
    current = score.read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    if group in VALIDATE:
        old = score.read_predictions(
            earlier.DIR / f"{group}-{i}.bin",
            earlier.OPS,
            earlier.weights(i),
            files,
            size,
        )
        for op in OLD:
            np.testing.assert_array_equal(
                current[OPS.index(op)], old[earlier.OPS.index(op)]
            )
    v = dict(zip(OPS, current, strict=True))
    if PROFILES[i][0] not in NFC:
        np.testing.assert_array_equal(v["expanded"], v["physical"])
    if PROFILES[i][0] == "mistral-legacy":
        np.testing.assert_array_equal(v["expanded"], v["corrected10"])
    n = sizes(group)
    for cutoff in CUTOFFS:
        np.testing.assert_array_equal(
            v[f"cut{cutoff}"], np.where(n <= cutoff, v["expanded"], v["corrected10"])
        )
    for cap in (512, 1024, 2048):
        take = n <= cap
        np.testing.assert_array_equal(v[f"cap{cap}"][take], v["corrected10"][take])
    choose = (n <= 32) | ((n <= 128) & (v["corrected10"] <= 16))
    np.testing.assert_array_equal(
        v["select"], np.where(choose, v["expanded"], v["corrected10"])
    )
    return current


def inputs(group):
    if group != "challenge":
        return piece_report.inputs(group)
    check_inputs(SOURCE, PINNED)
    y = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    assert len(y) == len(meta)
    kind = np.asarray([row[1] for row in meta])
    parts = {k: kind == k for k in ("command", "spacer", "graphic")}
    assert all(m.any() for m in parts.values()) and sum(
        m.sum() for m in parts.values()
    ) == len(y)
    return y, parts, None, (SOURCE, DIR)


def diagnostics(group, truth, parts, hashes, files):
    source = SOURCE if group == "challenge" else REQUESTS
    texts = json.loads(paths(group)[0].read_bytes())
    meta = json.loads((source / "groups.json").read_bytes())
    mask = parts["command"]
    codes = np.asarray([row[2] for row in meta])
    locale, idx = np.unique(codes[mask], return_inverse=True)
    assert len(locale) == 51
    accent = np.asarray([not unicodedata.is_normalized("NFC", s) for s in texts]) & mask
    vietnam = mask & (codes == "vi-VN")
    assert accent.any() and vietnam.any()
    focus = (
        "corrected",
        "short64",
        "forward",
        "direct10",
        "corrected10",
        "physical",
        "expanded",
        "cut48",
        "cut64",
        "cut96",
        "select",
    )
    results = {name: [] for name in focus}
    special = {}
    for i in EXACT:
        t = truth[:, i]
        out = load(group, i, hashes[i], files, len(t))
        command_totals = np.bincount(idx, t[mask])
        family = PROFILES[i][0]
        for op in focus:
            gap = out[OPS.index(op)] - t
            mag = np.abs(gap)
            large = t >= 20
            rates = mag[large] / t[large]
            by_lang = np.bincount(idx, mag[mask]) / command_totals
            tail = [
                np.quantile(rates, 0.99, method="higher"),
                np.mean(10 * gap[large] < -t[large]),
                rates.max(),
                mag[~large].max(),
                (mag[~large] <= 1).mean(),
            ]
            results[op].append((by_lang, tail))
            if family in NFC:
                special.setdefault(family, {})[op] = {
                    "non_nfc_command_wape": round(
                        float(100 * mag[accent].sum() / t[accent].sum()), 4
                    ),
                    "vi_command_wape": round(
                        float(100 * mag[vietnam].sum() / t[vietnam].sum()), 4
                    ),
                }
    checks = {}
    for name, items in results.items():
        scores, tails = zip(*items, strict=True)
        lang = 100 * np.mean(scores, axis=0)
        tail = np.asarray(tails)
        checks[name] = {
            "command_locales_under_5": int((lang < 5).sum()),
            "worst_command_locale": str(locale[lang.argmax()]),
            "worst_command_wape": round(float(lang.max()), 4),
            "mean_family_p99_pct": round(float(100 * tail[:, 0].mean()), 4),
            "under_by_over_10_pct": round(float(100 * tail[:, 1].mean()), 4),
            "worst_pct": round(float(100 * tail[:, 2].max()), 4),
            "worst_under_20_abs_tokens": int(tail[:, 3].max()),
            "within_one_under_20_pct": round(float(100 * tail[:, 4].mean()), 4),
        }
    return {
        "non_nfc_commands": int(accent.sum()),
        "vi_commands": int(vietnam.sum()),
        "nfc_families": special,
        "methods": checks,
    }


def evaluate(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    raw, parts, language, verify = inputs(group)
    result = score.aggregate(
        group, hashes, files, OPS, load, raw, parts, language, verify
    )
    if group in ("requests", "challenge"):
        truth, _ = score.independent_counts(raw, *verify)
        result["checks"] = diagnostics(group, truth, parts, hashes, files)
    print(group, result["documents"], flush=True)
    for label, m in result["methods"].items():
        print(label, m["wape"], m["max_wape"], m.get("mae_under_20"), flush=True)
    return result


def performance(group, i, sha):
    files = {p.name: digest(p) for p in paths(group)}
    runs = []
    for index in range(PROCESSES):
        run = json.loads(runfile(group, i, index).read_bytes())
        validate(run, group, "exact:" + model(i), index, files, sha, timed(group))
        if runs:
            assert (
                runs[0]["counts"] == run["counts"]
                and runs[0]["executable"] == run["executable"]
            )
        runs.append(run)
    pred = runs[0]["counts"]
    if group == "128000":
        reference = json.loads(world.runfile(group, i, 0).read_bytes())["counts"]
        for name in ("regular", "sampled", "corrected"):
            assert reference[name] == pred[name]
        truth = np.asarray(reference["regular"], dtype=np.int64)
    else:
        source = DIR if group == "challenge" else earlier.DIR
        truth = np.fromfile(source / f"truth-{i}.bin", "<u4").astype(np.int64)
        original = load(group, i, sha, files, len(truth))
        for name in pred.keys() & set(OPS):
            np.testing.assert_array_equal(original[OPS.index(name)], pred[name])
    np.testing.assert_array_equal(truth, pred["regular"])
    methods = {}
    for op, counts in pred.items():
        v = timing(runs, op, len(truth), int(truth.sum()))
        v["wape"] = round(float(100 * np.abs(truth - counts).sum() / truth.sum()), 4)
        methods[op] = v
    return {
        "methods": methods,
        "files": files,
        "documents": len(truth),
        "executable": runs[0]["executable"],
    }


def report(stage):
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(h) for i, h in hashes.items()
        },
        "observed": json.loads((DIR / "summary.json").read_bytes()),
    }
    for group in VALIDATE:
        data[group] = evaluate(group, hashes)
    if stage == "validation":
        return data
    assert data == json.loads(FROZEN.read_bytes())
    data["challenge"] = evaluate("challenge", hashes)
    data["test_digests"] = PINNED
    if stage == "accuracy":
        return data
    data["timing_protocol"] = {
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
    }
    runs = {}
    for group, i in TRIALS + TEST:
        runs.setdefault(group, {})[PROFILES[i][0]] = performance(group, i, hashes[i])
    assert len({row["executable"] for r in runs.values() for row in r.values()}) == 1
    data["timings"] = runs
    data["summaries"] = {k: summary(list(g.values())) for k, g in runs.items()}
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "accuracy", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    dest = {"validation": FROZEN, "accuracy": DIR / "accuracy.json", "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
