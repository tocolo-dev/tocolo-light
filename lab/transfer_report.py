"""Audit the frozen Rust preview against each local tokenizer and peer."""

import argparse
import functools
import json
from collections import defaultdict

import command_benchmark as commands
import family_timing
import four_report
import language_report as score
import numpy as np
import preview
import six_benchmark as six
import transfer_benchmark as suite
from boundary_count import EXACT
from boundary_report import export
from energy import BASE, digest
from language_benchmark import check_inputs
from length_bound import summarize
from panel_report import checksum
from profiles import PROFILES, ROOT
from transfer_benchmark import JOBS, LIMITS, OPS, PREVIOUS, paths, weights
from transfer_references import DIR, PINNED, SOURCE

REPORT = ROOT / "docs/transfer.json"
FROZEN = DIR / "frozen.json"
ACCURACY = DIR / "accuracy.json"
SOURCES = {
    "aya": ("instruction", "answer"),
    "xnli": ("premise", "hypothesis"),
    "ultrachat": ("prompt", "reply", "history"),
    "github": ("operation", "schema"),
}
FOCUS = ("bytes4", "chars4", "fast", "balanced", "both", "short48")


@functools.lru_cache(maxsize=1)
def lengths(group):
    texts = [s for path in paths(group) for s in json.loads(path.read_bytes())]
    return np.array([len(t.encode()) for t in texts]), np.array(list(map(len, texts)))


def inputs():
    check_inputs(SOURCE, PINNED)
    data = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    assert len(meta) == len(data)
    kind = np.array([r[1] for r in meta])
    lang = np.array([r[2] for r in meta])
    by_source = {k: np.isin(kind, v) for k, v in SOURCES.items()}
    assert np.all(sum(by_source.values()) == 1)
    parts = {name: kind == name for name in sorted(set(kind))}
    parts.update(by_source)
    # Keep the seven- and fifteen-language sources separate even where
    # their language names overlap.
    for source, count in (("aya", 7), ("xnli", 15)):
        sel = by_source[source]
        assert len(set(lang[sel])) == count
        for name in sorted(set(lang[sel])):
            parts[f"{source}-{name}"] = sel & (lang == name)
    return data, parts, None, (SOURCE, DIR)


def load(group, i, sha, files, size):
    m = score.read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    rows = dict(zip(OPS, m, strict=True))
    b, c = lengths(group)
    np.testing.assert_array_equal((b + 3) // 4, rows["bytes4"])
    np.testing.assert_array_equal((c + 3) // 4, rows["chars4"])
    for key, sel, other in (
        ("fast", b <= 2048, "corrected"),
        ("both", b > 4096, "balanced"),
        ("short48", b > 48, "balanced"),
    ):
        np.testing.assert_array_equal(rows[key][sel], rows[other][sel])
    if PROFILES[i][0] == "mistral-legacy":
        np.testing.assert_array_equal(rows["short48"], rows["balanced"])
    if group == "challenge":
        previous = score.read_predictions(
            commands.DIR / f"{group}-{i}.bin",
            commands.OPS,
            commands.weights(i),
            files,
            size,
        )
        for op, old in (
            ("fast", "cap2048"),
            ("corrected", "corrected10"),
            ("direct", "direct10"),
        ):
            np.testing.assert_array_equal(rows[op], previous[commands.OPS.index(old)])
    if (group, i) in six.TRIALS:
        previous = score.read_predictions(
            six.DIR / f"{group}-{i}.bin", six.OPS, six.weights(i), files, size
        )
        for op, old in (
            ("balanced", "delta"),
            ("both", "delta_both"),
            ("deep", "deep"),
        ):
            np.testing.assert_array_equal(rows[op], previous[six.OPS.index(old)])
    return m


def fallback(estimate, actual, limit):
    close = np.abs(estimate - limit) <= 2 + (limit + 9) // 10
    return close, np.where(close, actual, estimate)


def reference(group, i, sha, files):
    if group in ("8192", "128000"):
        ref = json.loads((DIR / f"truth-{group}.json").read_bytes())
        assert ref["files"] == files
        truth = np.asarray(ref["counts"][str(i)], dtype=np.int64)
    else:
        folder = DIR if group == "transfer" else commands.DIR
        truth = np.fromfile(folder / f"truth-{i}.bin", "<u4").astype(np.int64)
    rows = dict(zip(OPS, load(group, i, sha, files, len(truth)), strict=True))
    if group == "transfer":
        for limit in LIMITS:
            rows[f"near{limit}"] = fallback(
                rows["balanced"].astype(np.int64), truth, limit
            )[1]
    return truth, rows


def frozen(weights_by_family):
    # Validate the actual preview module on already-scored data before scoring
    # any new transfer input. This fixes both source code and coefficients.
    previous = {}
    for group in PREVIOUS:
        files = {p.name: digest(p) for p in paths(group)}
        rows = {}
        for g, i in JOBS:
            if g != group:
                continue
            truth, answers = reference(group, i, weights_by_family[i], files)
            rows[PROFILES[i][0]] = {
                name: round(float(np.abs(truth - a).sum() * 100 / truth.sum()), 4)
                for name, a in answers.items()
            }
        previous[group] = {"files": files, "families": rows, "documents": len(truth)}
    source = {
        name: digest(ROOT / "lab" / name)
        for name in (
            "preview.rs",
            "boundary.rs",
            "stream.rs",
            "six.rs",
            "transfer_bench.rs",
            "transfer_benchmark.py",
        )
    }
    return {
        "reference": BASE,
        "source": source,
        "executable": digest(suite.NATIVE / "target/release/v2-benchmark"),
        "parameter_manifest": digest(preview.PARAMETERS),
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(h) for i, h in weights_by_family.items()
        },
        "test_digests": PINNED,
        "limits": list(LIMITS),
        "previous": previous,
    }


def thresholds(t, p, limit):
    close, v = fallback(p, t, limit)
    over = t > limit
    raw = (p > limit) != over
    bad = over & (v <= limit)
    early = (~over) & (v > limit)
    return {
        "comparisons": len(t),
        "true_over": int(over.sum()),
        "fallbacks": int(close.sum()),
        "before_false_accept": int((raw & over).sum()),
        "before_false_reject": int((raw & ~over).sum()),
        "false_accept": int(bad.sum()),
        "false_reject": int(early.sum()),
        "worst_overrun": int((t[bad] - limit).max(initial=0)),
    }


def diagnostics(t, parts, hashes, files):
    # Do not pool token denominators across model families. Tails below
    # summarize paired model/input outcomes and are labeled separately.
    tails = defaultdict(list)
    cells = defaultdict(list)
    budgets = {k: {} for k in LIMITS}
    families = {}
    for i in EXACT:
        family = PROFILES[i][0]
        y = t[:, i]
        m = load("transfer", i, hashes[i], files, len(y)).astype(np.int64)
        rows = dict(zip(OPS, m, strict=True))
        estimates = rows["balanced"]
        for limit in LIMITS:
            budgets[limit][family] = thresholds(y, estimates, limit)
        big = y >= 20
        for method in FOCUS:
            scores = rows[method]
            gap = scores - y
            tails[method].append(gap)
            by_source = [
                100 * np.abs(gap[parts[k]]).sum() / y[parts[k]].sum() for k in SOURCES
            ]
            cells[method].append(by_source)
        families[family] = {}
        for name in ("fast", "balanced"):
            diff = rows[name] - y
            rates = np.abs(diff[big]) / y[big]
            families[family][name] = {
                "within_five_20_plus": round(float(100 * np.mean(rates <= 0.05)), 4),
                "p99_20_plus": round(
                    float(100 * np.quantile(rates, 0.99, method="higher")), 4
                ),
                "within_one_under_20": round(
                    float(100 * np.mean(np.abs(diff[~big]) <= 1)), 4
                ),
                "worst_overestimate_tokens": int(diff.max()),
                "worst_underestimate_tokens": int(-diff.min()),
            }
    target = t[:, EXACT].T.flatten()
    pooled = {}
    for k, gaps in tails.items():
        p = target + np.concatenate(gaps)
        pooled[k] = distribution(target, p)
        pooled[k]["equal_source_wape"] = round(float(np.mean(cells[k])), 4)
        gap = np.abs(p - target)
        simple = np.abs(np.concatenate(tails["bytes4"]))
        pooled[k]["closer_than_bytes4"] = int((gap < simple).sum())
        pooled[k]["tied_with_bytes4"] = int((gap == simple).sum())
        pooled[k]["further_than_bytes4"] = int((gap > simple).sum())
    limits = {}
    for k, v in budgets.items():
        total = {
            name: (max if name == "worst_overrun" else sum)(f[name] for f in v.values())
            for name in next(iter(v.values()))
        }
        limits[str(k)] = {"total": total, "families": v}
    return {"pooled": pooled, "limits": limits, "families": families}


def distribution(t, p):
    diff = p - t
    mask = t >= 20
    rate = np.abs(diff[mask]) / t[mask]
    a = np.abs(diff)
    bins = {}
    for low, high in [(0, 20), (20, 100), (100, 500), (500, 2000), (2000, None)]:
        sel = t >= low
        if high is not None:
            sel &= t < high
        if not sel.any():
            continue
        bins[str(low)] = {
            "count": int(sel.sum()),
            "wape": round(float(a[sel].sum() * 100 / t[sel].sum()), 4),
            "mae": round(float(a[sel].mean()), 4),
            "within_five_pct": round(float(np.mean(20 * a[sel] <= t[sel]) * 100), 4),
            "within_one_token_pct": round(float(np.mean(a[sel] <= 1) * 100), 4),
        }
    return {
        "comparisons": len(p),
        "count_20_plus": int(mask.sum()),
        "by_minimum": bins,
        "p90_20_plus": round(float(100 * np.quantile(rate, 0.90, method="higher")), 4),
        "p99_20_plus": round(float(100 * np.quantile(rate, 0.99, method="higher")), 4),
        "worst_20_plus": round(float(100 * rate.max()), 4),
        "within_five_20_plus": round(float(100 * np.mean(rate <= 0.05)), 4),
        "under_by_over_ten_20_plus": round(
            float(100 * np.mean(10 * diff[mask] < -t[mask])), 4
        ),
        "within_one_under_20": round(float(100 * np.mean(a[~mask] <= 1)), 4),
        "worst_under_20": int(a[~mask].max()),
    }


def report(stage):
    h = {i: weights(i) for i in EXACT}
    out = frozen(h)
    if stage == "freeze":
        return out
    assert out == json.loads(FROZEN.read_bytes())
    raw, parts, lang, check = inputs()
    truth, ref = score.independent_counts(raw, *check)
    assert all(m["differences"] == 0 for m in ref["checks"].values())
    files = {p.name: digest(p) for p in paths("transfer")}
    out["transfer"] = score.aggregate(
        "transfer", h, files, OPS, load, raw, parts, lang, check
    )
    out["diagnostics"] = diagnostics(truth, parts, h, files)
    out["length_bound"] = summarize(paths("transfer"), truth)
    for name, m in out["transfer"]["methods"].items():
        print(name, m["wape"], m["max_wape"], m["within_5_pct_20_plus"], flush=True)
    if stage == "accuracy":
        return out
    assert out == json.loads(ACCURACY.read_bytes())
    out.update(family_timing.measure(suite, JOBS, h, reference))
    assert out["executable"] == out["timing_protocol"]["executable"]
    out["peers"] = four_report.peers(
        truth,
        parts,
        h,
        folder=DIR,
        group="transfer",
        suite=OPS,
        reader=load,
        method="balanced",
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "accuracy", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    targets = {"freeze": FROZEN, "accuracy": ACCURACY, "report": REPORT}
    export(targets[args.stage], report(args.stage), args.check)
