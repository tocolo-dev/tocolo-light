"""Check learned pieces and earlier count estimates against independent raw totals."""

import argparse
import json

import four_benchmark as four
import four_report
import language_report as shared
import numpy as np
import world_benchmark as world
import world_report
from boundary_count import EXACT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest
from energy_report import timing
from language_benchmark import check_inputs
from panel_references import model
from panel_report import checksum
from piece_benchmark import (
    DIR,
    JOBS,
    OLD,
    OPS,
    TEST,
    TIMED,
    VALIDATE,
    paths,
    runfile,
    weights,
)
from piece_references import PINNED, SOURCE
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/pieces.json"
FROZEN = DIR / "validation.json"


def load(group, i, sha, files, size):
    current = shared.read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    if group in VALIDATE:
        prior = four if group == "applications" else world
        old = shared.read_predictions(
            prior.DIR / f"{group}-{i}.bin", prior.OPS, prior.weights(i), files, size
        )
        for op in OLD:
            np.testing.assert_array_equal(
                current[OPS.index(op)], old[prior.OPS.index(op)]
            )

    # The median can be short-circuited in Rust. Audit it using all three counts.
    def pick(key):
        return current[OPS.index(key)]

    a = pick("forward")
    b = pick("reverse")
    c = pick("corrected")
    np.testing.assert_array_equal(pick("min"), np.minimum(a, b))
    np.testing.assert_array_equal(pick("median"), np.median([a, b, c], axis=0))
    if PROFILES[i][0] == "mistral-legacy":
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, c)
    return current


def inputs(group):
    if group == "applications":
        return four_report.application()
    if group != "requests":
        return world_report.inputs(group)
    check_inputs(SOURCE, PINNED)
    y = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    assert len(meta) == len(y)
    kinds = np.asarray([v[1] for v in meta])
    parts = {
        k: kinds == k
        for k in ("command", "clinc", "prompt", "reply", "task", "solution")
    }
    assert all(v.any() for v in parts.values()) and sum(
        v.sum() for v in parts.values()
    ) == len(meta)
    return y, parts, None, (SOURCE, DIR)


def evaluate(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    y, parts, languages, verify = inputs(group)
    result = shared.aggregate(
        group, hashes, files, OPS, load, y, parts, languages, verify
    )
    if group in ("applications", "requests"):
        truth, _ = shared.independent_counts(y, *verify)
        result["details"] = four_report.tail_report(
            hashes,
            truth,
            parts,
            folder=DIR if group == "requests" else four.DIR,
            group=group,
            loader=load,
            ops=OPS,
        )
    print(group, result["documents"], flush=True)
    for name, m in result["methods"].items():
        print(name, m["wape"], m["max_wape"], m["within_5_pct_20_plus"], flush=True)
    return result


def request_checks(hashes):
    """Check each switch point and characterize per-input mistakes."""
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    texts = json.loads((DIR / "inputs.json").read_bytes())
    assert len(texts) == len(meta)
    sizes = np.array([len(s.encode("utf-8")) for s in texts])
    tasks = np.array([row[1] for row in meta])
    commands = tasks == "command"
    locales, idx = np.unique(
        np.array([row[2] for row in meta])[commands], return_inverse=True
    )
    assert len(locales) == 51
    files = {"inputs.json": digest(DIR / "inputs.json")}
    stats = {}
    changes = {k: int((sizes <= k).sum()) for k in (32, 64, 128, 256)}
    for i in EXACT:
        truth = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        p = load("requests", i, hashes[i], files, len(truth))
        values = dict(zip(OPS, p, strict=True))
        for k in changes:
            np.testing.assert_array_equal(
                values[f"short{k}"],
                np.where(sizes <= k, values["forward"], values["corrected"]),
            )
        for name, left, right in (
            ("direct64", "forward", "direct"),
            ("median64", "median", "corrected"),
        ):
            np.testing.assert_array_equal(
                values[name], np.where(sizes <= 64, values[left], values[right])
            )
        large = truth >= 20
        for method, pred in values.items():
            delta = pred - truth
            ratios = np.abs(delta[large]) / truth[large]
            out = stats.setdefault(method, {"tails": [], "locales": []})
            out["tails"].append(
                [
                    np.quantile(ratios, 0.90, method="higher"),
                    np.quantile(ratios, 0.99, method="higher"),
                    np.mean(10 * delta[large] < -truth[large]),
                    np.max(ratios),
                    np.max(np.abs(delta[~large])),
                ]
            )
            out["locales"].append(
                np.bincount(idx, np.abs(delta[commands]))
                / np.bincount(idx, truth[commands])
            )
    methods = {}
    for method, v in stats.items():
        scores = np.asarray(v["tails"])
        wape = np.mean(v["locales"], axis=0) * 100
        methods[method] = {
            "mean_family_p90_pct": round(float(scores[:, 0].mean() * 100), 4),
            "mean_family_p99_pct": round(float(scores[:, 1].mean() * 100), 4),
            "under_by_over_10_pct": round(float(scores[:, 2].mean() * 100), 4),
            "worst_pct": round(float(scores[:, 3].max() * 100), 4),
            "worst_under_20_abs_tokens": int(scores[:, 4].max()),
            "command_locales_under_5": int((wape < 5).sum()),
            "worst_command_locale": str(locales[wape.argmax()]),
            "worst_command_wape": round(float(wape.max()), 4),
        }
    return {
        "inputs_at_or_below_byte_cutoff": {str(k): n for k, n in changes.items()},
        "methods": methods,
    }


def performance(group, i, sha):
    files = {p.name: digest(p) for p in paths(group)}
    runs = []
    for index in range(PROCESSES):
        run = json.loads(runfile(group, i, index).read_bytes())
        validate(run, group, "exact:" + model(i), index, files, sha, TIMED)
        if runs:
            assert run["counts"] == runs[0]["counts"]
            assert run["executable"] == runs[0]["executable"]
        runs.append(run)
    pred = runs[0]["counts"]
    t = np.asarray(pred["regular"], dtype=np.int64)
    if group == "panel":
        prev = json.loads(world.runfile(group, i, 0).read_bytes())["counts"]["regular"]
    else:
        folder = four.DIR if group == "applications" else DIR
        prev = np.fromfile(folder / f"truth-{i}.bin", "<u4")
    np.testing.assert_array_equal(t, prev)
    original = load(group, i, sha, files, len(t))
    rows = {}
    for op, values in pred.items():
        if op in OPS:
            np.testing.assert_array_equal(values, original[OPS.index(op)])
        v = timing(runs, op, len(t), int(t.sum()))
        v["wape"] = round(float(100 * np.abs(t - values).sum() / t.sum()), 4)
        rows[op] = v
    return {
        "methods": rows,
        "executable": runs[0]["executable"],
        "documents": len(t),
        "files": files,
    }


def report(stage):
    hashes = {i: weights(i) for i in EXACT}
    data = {
        "reference": BASE,
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(d) for i, d in hashes.items()
        },
        "observed": json.loads((DIR / "summary.json").read_bytes()),
    }
    for group in VALIDATE:
        data[group] = evaluate(group, hashes)
    if stage == "validation":
        return data
    assert data == json.loads(FROZEN.read_bytes())
    data["requests"] = evaluate("requests", hashes)
    data["test_digests"] = PINNED
    if stage == "accuracy":
        return data
    data["request_checks"] = request_checks(hashes)
    data["timing_protocol"] = {
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
    }
    timings = {}
    for group, i in JOBS + TEST:
        timings.setdefault(group, {})[PROFILES[i][0]] = performance(group, i, hashes[i])
    assert len({v["executable"] for g in timings.values() for v in g.values()}) == 1
    data["timings"] = timings
    data["summaries"] = {
        k: world_report.summary(list(g.values())) for k, g in timings.items()
    }
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "accuracy", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    output = {"validation": FROZEN, "accuracy": DIR / "accuracy.json", "report": REPORT}
    export(output[args.stage], report(args.stage), args.check)
