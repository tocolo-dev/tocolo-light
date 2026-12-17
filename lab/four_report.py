"""Audit four-byte scoring, earlier models and independent application counts."""

import argparse
import json
from statistics import fmean

import language_report as shared
import numpy as np
import world_benchmark as world
import world_report
from app_peers import METHODS, fingerprints
from app_references import PINNED, SOURCE
from boundary_count import EXACT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import errors, timing
from four_benchmark import (
    DIR,
    JOBS,
    OLD,
    OPS,
    TRIALS,
    VALIDATE,
    paths,
    runfile,
    timed,
    weights,
)
from language_benchmark import check_inputs
from length_bound import summarize
from panel_references import model
from panel_report import checksum
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/four.json"
FROZEN = DIR / "validation.json"


def load(group, i, sha, files, size):
    current = shared.read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    if group in VALIDATE:
        old = shared.read_predictions(
            world.DIR / f"{group}-{i}.bin", world.OPS, world.weights(i), files, size
        )
        for op in OLD:
            np.testing.assert_array_equal(
                current[OPS.index(op)], old[world.OPS.index(op)]
            )
    return current


def application():
    check_inputs(SOURCE, PINNED)
    label = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    assert len(meta) == len(label)
    kind = np.array([v[1] for v in meta])
    parts = {k: kind == k for k in ("prompt", "reply", "command", "tool")}
    assert all(m.any() for m in parts.values()) and sum(
        m.sum() for m in parts.values()
    ) == len(kind)
    assert len({v[2] for v in meta if v[1] == "command"}) == 51
    return label, parts, None, (SOURCE, DIR)


def details(label, pred):
    # Relative error is particularly hard to interpret for a short utterance.
    diff = abs(label - pred)
    return {
        "wape": round(float(diff.sum() * 100 / label.sum()), 4),
        "mean_abs_tokens": round(float(diff.mean()), 4),
        "p90_abs_tokens": int(np.quantile(diff, 0.9, method="higher")),
        "within_one_pct": round(float(100 * (diff <= 1).mean()), 4),
        "exact_pct": round(float(100 * (diff == 0).mean()), 4),
    }


def tail_report(
    hashes, truth, parts, *, folder=DIR, group="applications", loader=load, ops=OPS
):
    out = {}
    files = {"inputs.json": digest(folder / "inputs.json")}
    for i in EXACT:
        rows = loader(group, i, hashes[i], files, len(truth))
        t = truth[:, i]
        subsets = {**parts, "short": t < 20, "longer": t >= 20}
        out[PROFILES[i][0]] = {
            name: {
                op: details(t[mask], v[mask]) for op, v in zip(ops, rows, strict=True)
            }
            for name, mask in subsets.items()
        }
    # Give each tokenizer equal weight. Keep a separate breakdown of all
    # measures for the o200k route, including whole-token quantiles.
    mean = {}
    for name, v in out["o200k"].items():
        mean[name] = {
            op: {
                k: round(fmean(row[name][op][k] for row in out.values()), 4)
                for k in stats
                if k != "p90_abs_tokens"
            }
            for op, stats in v.items()
        }
    return {"family_mean": mean, "o200k": out["o200k"]}


def evaluate(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    inputs = application() if group == "applications" else world_report.inputs(group)
    result = shared.aggregate(group, hashes, files, OPS, load, *inputs)
    print(group, result["documents"], flush=True)
    for name, m in result["methods"].items():
        print(name, m["wape"], m["max_wape"], m["within_5_pct_20_plus"], flush=True)
    return result


def performance(group, i, sha):
    files = {p.name: digest(p) for p in paths(group)}
    ops = timed(group)
    runs = []
    for index in range(PROCESSES):
        run = json.loads(runfile(group, i, index).read_bytes())
        validate(run, group, "exact:" + model(i), index, files, sha, ops)
        if runs:
            assert runs[0]["counts"] == run["counts"]
            assert runs[0]["executable"] == run["executable"]
        runs.append(run)
    pred = runs[0]["counts"]
    if group == "applications":
        truth = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        np.testing.assert_array_equal(truth, pred["regular"])
    else:
        old = json.loads(world.runfile(group, i, 0).read_bytes())["counts"]
        truth = np.asarray(old["regular"], dtype=np.int64)
        for op in old.keys() & pred.keys():
            assert old[op] == pred[op]
    if group != "128000":
        reference = load(group, i, sha, files, len(truth))
        for op in OPS if group == "applications" else ops:
            if op in pred:
                np.testing.assert_array_equal(reference[OPS.index(op)], pred[op])
    rows = {}
    for op in ops:
        v = timing(runs, op, len(truth), int(truth.sum()))
        v["wape"] = round(float(100 * np.abs(truth - pred[op]).sum() / truth.sum()), 4)
        rows[op] = v
    return {
        "executable": runs[0]["executable"],
        "files": files,
        "documents": len(truth),
        "methods": rows,
    }


def peers(
    target,
    parts,
    hashes,
    *,
    folder=DIR,
    group="applications",
    suite=OPS,
    reader=load,
    method="corrected",
):
    result = {}
    files = {"inputs.json": digest(folder / "inputs.json")}
    for runtime, (family, ops) in METHODS.items():
        i = next(j for j in EXACT if PROFILES[j][0] == family)
        truth = target[:, i]
        current = reader(group, i, hashes[i], files, len(truth))
        baseline = current[suite.index(method)]
        runs = []
        for idx in range(PROCESSES):
            run = json.loads((folder / f"peers-{runtime}-{idx}.json").read_bytes())
            validate(run, group, family, idx, files, fingerprints()[runtime], ops)
            if runs:
                assert (
                    runs[0]["counts"] == run["counts"]
                    and runs[0]["version"] == run["version"]
                )
            runs.append(run)
        rows = {}
        for op in ops:
            counts = np.asarray(runs[0]["counts"][op], np.int64)
            if op in suite:
                np.testing.assert_array_equal(counts, current[suite.index(op)])
            val = timing(runs, op, len(truth), int(truth.sum()))
            val.update(errors(truth.tolist(), counts.tolist()))
            val["groups"] = {k: details(truth[m], counts[m]) for k, m in parts.items()}
            delta = abs(counts - truth) - abs(baseline - truth)
            val[method + "_closer"] = int((delta > 0).sum())
            val["ties"] = int((delta == 0).sum())
            val["peer_closer"] = int((delta < 0).sum())
            rows[op] = val
        result[runtime] = {
            "version": runs[0]["version"],
            "family": family,
            "methods": rows,
            "sources": fingerprints()[runtime],
        }
    return result


def report(stage):
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(d) for i, d in hashes.items()
        },
    }
    for group in VALIDATE:
        data[group] = evaluate(group, hashes)
    if stage == "validation":
        return data
    assert data == json.loads(FROZEN.read_bytes())
    data["applications"] = evaluate("applications", hashes)
    data["test_digests"] = PINNED
    labels, parts, _, verify = application()
    truth, _ = shared.independent_counts(labels, *verify)
    data["length_bound"] = summarize(paths("applications"), truth)
    data["details"] = tail_report(hashes, truth, parts)
    if stage == "accuracy":
        return data
    data["timing_protocol"] = {
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
    }
    timing_sets = {}
    for group, i in JOBS + TRIALS:
        timing_sets.setdefault(group, {})[PROFILES[i][0]] = performance(
            group, i, hashes[i]
        )
    assert (
        len(
            {
                row["executable"]
                for rows in timing_sets.values()
                for row in rows.values()
            }
        )
        == 1
    )
    data["timings"] = timing_sets
    data["peers"] = peers(truth, parts, hashes)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "accuracy", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    path = {"validation": FROZEN, "accuracy": DIR / "accuracy.json", "report": REPORT}[
        args.stage
    ]
    export(path, report(args.stage), args.check)
