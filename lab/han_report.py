"""Check script routing, compare counts and retain only aggregate information."""

import argparse
import functools
import json

import confirm_report as previous
import document_report as docs
import family_timing
import field_references
import han_benchmark as suite
import numpy as np
import practical_report as paired
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from han_benchmark import (
    CHINESE,
    DIR,
    GROUP,
    JOBS,
    METHODS,
    OPS,
    SOURCE,
    VALIDATE,
    check_frozen,
    paths,
    selected,
)
from language_report import independent_counts, read_predictions
from profiles import PROFILES, ROOT
from query_report import stats

REPORT = ROOT / "docs/han.json"
PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"


@functools.cache
def lengths(group):
    texts = [s for path in paths(group) for s in json.loads(path.read_bytes())]
    return (
        np.array([len(s.encode()) for s in texts]),
        np.array(list(map(len, texts))),
        np.array([s.isascii() for s in texts]),
    )


@functools.cache
def old_tables():
    prior = suite.document_benchmark.check_frozen()
    return prior["parameters"], prior["previous_parameters"]


def reference(group, i, sha, files):
    if group == CHINESE:
        source = {p.name: digest(p) for p in paths(GROUP)}
        y, p = reference(GROUP, i, sha, source)
        use = np.array(selected())
        return y[use], {k: v[use] for k, v in p.items()}
    name = PROFILES[i][0]
    if group == GROUP:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        control = {}
    elif group == "documents":
        y, control = docs.reference(group, i, old_tables()[0][name], files)
    else:
        y, control = previous.reference(group, i, old_tables()[1][name], files)
    z = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, z.astype(np.int64), strict=True))
    b, c, ascii_only = lengths(group)
    equal = np.testing.assert_array_equal
    equal(p["bytes4"], (b + 3) // 4)
    equal(p["chars4"], (c + 3) // 4)
    for k in METHODS:
        assert (p[k] <= b).all()
        if k in control:
            equal(p[k], control[k])
    for mode in ("fast", "balanced"):
        route = p["route_" + mode]
        assert np.isin(route, [1, 2]).all()
        assert not (route[(b < 24) | ascii_only] == 2).any()
        same = route == 1
        equal(p["next_" + mode][same], p["han_" + mode][same])
    equal(p["solo"][p["route_fast"] == 1], p["next_fast"][p["route_fast"] == 1])
    small = b <= 2048
    equal(p["route_balanced"][small], p["route_fast"][small])
    common = small & (p["route_fast"] == 2)
    equal(p["han_fast"][common], p["han_balanced"][common])
    for n in (512, 1024):
        equal(p[f"pair{n}"][b <= n], p["han_fast"][b <= n])
    equal(
        p["blend"],
        np.rint((p["han_balanced"] + p["next_balanced"]) * 0.5).astype(np.int64),
    )
    return y, p


def accuracy(y, p):
    entry = stats(y, p)
    ok = y >= 20
    if ok.any():
        miss = p[ok] - y[ok]
        absolute = np.abs(100 * miss / y[ok])
        entry.update(
            count_20_plus=int(ok.sum()),
            p95_20_plus=round(float(np.quantile(absolute, 0.95, method="higher")), 5),
            worst_20_plus=round(float(absolute.max()), 5),
            misses_over_10_pct=int((abs(miss) * 10 > y[ok]).sum()),
            under_by_over_10_pct=int((-miss * 10 > y[ok]).sum()),
        )
    return entry


def categories(group):
    if group not in (GROUP, "documents", "field"):
        return {}
    src = {GROUP: SOURCE, "documents": docs.SOURCE, "field": field_references.SOURCE}[
        group
    ]
    types = np.array([k for _, k, _ in json.loads((src / "groups.json").read_bytes())])
    use = {k: types == k for k in sorted(set(types))}
    if group == GROUP:
        use[CHINESE] = np.array(selected())
        use["japanese"] = ~use[CHINESE]
        use["chinese_short"] = use[CHINESE] & ~np.char.startswith(types, "long_")
        use["chinese_long"] = np.char.startswith(types, "long_")
    if group == "documents":
        use["chinese"] = np.isin(types, ["multifieldqa_zh", "vcsum", "dureader"])
    return use


def splits(y, p, fast, balanced, b, use):
    return {
        "texts": int(use.sum()),
        "bytes": int(b[use].sum()),
        "fast_selected": int(fast[use].sum()),
        "balanced_selected": int(balanced[use].sum()),
        "methods": {k: accuracy(y[:, use], a[:, use]) for k, a in p.items()},
    }


def uncertainty(y, p, keep):
    # Resample each article with all retained fields. C3 conversations
    # and LongBench contexts are independent units within their sources.
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    kinds = np.array(
        [k.removesuffix("_context").removesuffix("_question") for _, k, _ in meta]
    )[keep]
    articles = np.array([j for _, _, j in meta])[keep]
    strata = []
    for name in sorted(set(kinds)):
        mask = kinds == name
        _, labels = np.unique(articles[mask], return_inverse=True)
        strata.append((mask, labels))
    trials = paired.bootstrap(y[:, keep], [a[:, keep] for a in p.values()], strata)
    estimates = dict(zip(p, trials, strict=True))
    differences = {}
    for a, ref in (
        ("solo", "next_fast"),
        ("han_fast", "solo"),
        ("han_fast", "next_fast"),
        ("han_balanced", "next_balanced"),
        ("blend", "next_balanced"),
        ("han_fast", "pair512"),
        ("han_fast", "pair1024"),
    ):
        diff = abs(p[a][:, keep] - y[:, keep]) - abs(p[ref][:, keep] - y[:, keep])
        differences[f"{a}_minus_{ref}"] = {
            "point_pp": round(
                float((100 * diff.sum(axis=1) / y[:, keep].sum(axis=1)).mean()), 5
            ),
            "ci95_pp": paired.interval(estimates[a] - estimates[ref]),
            "closer": int((diff < 0).sum()),
            "equal": int((diff == 0).sum()),
            "further": int((diff > 0).sum()),
        }
    return {"seed": paired.SEED, "repeats": paired.REPEATS, "differences": differences}


def panel(group, tables):
    files = {p.name: digest(p) for p in paths(group)}
    rows = [reference(group, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in rows])
    p = {k: np.stack([z[k] for _, z in rows]) for k in METHODS}
    fast = rows[0][1]["route_fast"] == 2
    balanced = rows[0][1]["route_balanced"] == 2
    for _, z in rows:
        np.testing.assert_array_equal(fast, z["route_fast"] == 2)
        np.testing.assert_array_equal(balanced, z["route_balanced"] == 2)
    b = lengths(group)[0]
    fields = categories(group)
    out = splits(y, p, fast, balanced, b, np.ones(len(b), dtype=bool))
    out["groups"] = {
        k: splits(y, p, fast, balanced, b, m) for k, m in fields.items() if m.any()
    }
    if balanced.any():
        out["routed"] = splits(y, p, fast, balanced, b, balanced)
    if group == GROUP:
        raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, audit = independent_counts(raw, SOURCE, DIR)
        np.testing.assert_array_equal(raw, truth)
        np.testing.assert_array_equal(truth[:, EXACT].T, y)
        use = fields[CHINESE]
        texts = json.loads((DIR / "inputs.json").read_bytes())
        assert json.loads((DIR / "chinese.json").read_bytes()) == [
            s for s, keep in zip(texts, use, strict=True) if keep
        ]
        out["independent"] = audit
        out["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        out["chinese_paired"] = uncertainty(y, p, use)
        out["chinese_families"] = {
            PROFILES[i][0]: {
                k: round(float(100 * abs(z[k][use] - t[use]).sum() / t[use].sum()), 5)
                for k in METHODS
            }
            for i, (t, z) in zip(EXACT, rows, strict=True)
        }
    print(
        group,
        int(fast.sum()),
        {k: round(t["wape"], 3) for k, t in out["methods"].items()},
        flush=True,
    )
    return out


def report(stage):
    result = check_frozen()
    tables = {i: result["parameters"][PROFILES[i][0]] for i in EXACT}
    result["validation"] = {g: panel(g, tables) for g in VALIDATE}
    if stage != "validation":
        assert result == json.loads(PRIOR.read_bytes())
        result[GROUP] = panel(GROUP, tables)
    if stage == "report":
        assert result == json.loads(SCORES.read_bytes())
        result.update(family_timing.measure(suite, JOBS, tables, reference))
        assert result["timing_protocol"]["executable"] == result["executable"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
