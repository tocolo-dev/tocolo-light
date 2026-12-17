"""Check the combined routes against their components before opening new results."""

import argparse
import functools
import json

import family_timing
import han_report
import length_bound
import multirate_report
import numpy as np
import policy_benchmark as suite
import practical_report as paired
import quad_report
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from language_report import independent_counts, read_predictions
from policy_benchmark import (
    DIR,
    GROUPS,
    JOBS,
    METHODS,
    OPS,
    SOURCE,
    VALIDATE,
    check_frozen,
    paths,
)
from policy_references import select
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/policies.json"
equal = np.testing.assert_array_equal


@functools.cache
def layout(group):
    texts = [s for f in paths(group) for s in json.loads(f.read_bytes())]
    if group in GROUPS:
        source = json.loads((DIR / "inputs.json").read_bytes())
        assert [s for s, use in zip(source, select(group), strict=True) if use] == texts
    return (
        np.array([len(s.encode()) for s in texts]),
        np.array(list(map(len, texts))),
        np.array([s.isascii() for s in texts]),
    )


@functools.cache
def controls(folder):
    return json.loads(folder.read_bytes())["parameters"]


def prior(group, i, files):
    name = PROFILES[i][0]
    rows = {}
    y = None
    for study, include in (
        (han_report, (*suite.han.VALIDATE, suite.han.GROUP)),
        (quad_report, suite.quad.GROUPS),
        (multirate_report, ("documents",)),
    ):
        if group not in include:
            continue
        t, old = study.reference(group, i, controls(study.suite.FROZEN)[name], files)
        if y is not None:
            equal(t, y)
        y = t
        for k, z in old.items():
            if k in rows:
                equal(z, rows[k])
            rows[k] = z
    assert y is not None
    return y, rows


def reference(group, i, sha, files):
    if group in GROUPS:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        y, old = y[select(group)], {}
    else:
        y, old = prior(group, i, files)
    pred = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, pred.astype(np.int64), strict=True))
    b, c, ascii_only = layout(group)
    for k, z in p.items():
        key = {"han2": "han_fast", "han4": "han_balanced"}.get(k, k)
        if key in old:
            equal(z, old[key])
        if k.startswith("route_"):
            assert np.isin(z, (1, 2)).all()
            assert (z[(b < 24) | ascii_only] == 1).all()
        else:
            assert (z <= b).all()
    equal(p["bytes4"], (b + 3) // 4)
    equal(p["chars4"], (c + 3) // 4)
    equal(p["through128"], np.where(b <= 128, p["blocks"], p["direct4"]))
    fast = p["route_fast"] == 2
    detailed = p["route_balanced"] == 2
    small = b <= 2048
    equal(fast[small], detailed[small])
    equal(p["han2"][~fast], p["next_fast"][~fast])
    anchor = p["next_balanced"]
    equal(p["han4"][~detailed], anchor[~detailed])
    equal(p["sparse"][small], p["next_fast"][small])
    equal(p["dense"][b <= 4096], anchor[b <= 4096])
    equal(p["selective"][b <= 128], anchor[b <= 128])
    prefix = (b > 128) & (b <= 2048)
    equal(p["selective"][prefix], p["next_fast"][prefix])
    if group == "documents":
        equal(p["sparse"][~small], old["tri2_half"][~small])
        complete = b <= 8192 + 6
        equal(p["dense"][complete], old["full_balanced"][complete])
        for lo, hi, key in (
            (128, 4096, "fast4"),
            (4096, 32767, "tri4_quarter"),
            (32767, 131071, "tri8_quarter"),
        ):
            use = (b > lo) & (b <= hi)
            equal(p["selective"][use], old[key][use])
    equal(p["policy_fast"], np.where(fast, p["han2"], p["sparse"]))
    combined = np.minimum(anchor, np.rint((anchor + p["han4"]) * 0.5).astype(np.int64))
    han = np.where(b <= 4096, p["han4"], combined)
    ordinary = np.where((b > 128) & (b < 8192), p["blocks"], p["dense"])
    equal(p["policy_shared"], np.where(detailed, han, ordinary))
    equal(p["policy_detailed"], np.where(detailed, han, p["dense"]))
    equal(p["fast_cached"], p["policy_fast"])
    equal(p["fast_grouped"], p["policy_fast"])
    equal(p["detailed_grouped"], p["policy_detailed"])
    return y, p


def metadata(group):
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    keep = np.array(select(group))
    names = np.array([k for _, k, _ in meta])[keep]
    ids = np.array([j for _, _, j in meta])[keep]
    # Retain all fields and translations of a selected source item together.
    strata = np.array(
        [
            "chat" if k in ("prompt", "reply", "dialogue") else k.split("_")[0]
            for k in names
        ]
    )
    return names, ids, strata


def headroom(y, p):
    """Retrospective misses when reserving a little extra for raw text."""
    # Reference length controls only the reporting group. The allowance
    # itself is computed with the estimate alone, always rounded up.
    out = {}
    for name, use in (("short", y < 20), ("other", y >= 20)):
        if not use.any():
            continue
        rows = {}
        for k, z in p.items():
            before = int(use.sum())
            misses = {}
            for pct in (0, 5, 10, 20, 50):
                allowance = (z * (100 + pct) + 99) // 100
                count = int(((y > allowance) & use).sum())
                assert count <= before
                misses[str(pct)] = count
                before = count
            rows[k] = misses
        out[name] = {"counts": int(use.sum()), "misses": rows}
    return out


def uncertainty(y, p, ids, sources):
    strata = []
    for source in sorted(set(sources)):
        use = sources == source
        _, labels = np.unique(ids[use], return_inverse=True)
        strata.append((use, labels))
    results = paired.bootstrap(y, list(p.values()), strata)
    trials = dict(zip(p, results, strict=True))
    differences = {}
    for a, ref in (
        ("through128", "direct4"),
        ("through128", "next_fast"),
        ("sparse", "next_fast"),
        ("policy_fast", "sparse"),
        ("policy_fast", "next_fast"),
        ("dense", "next_balanced"),
        ("selective", "next_fast"),
        ("selective", "next_balanced"),
        ("policy_detailed", "dense"),
        ("policy_shared", "next_balanced"),
        ("policy_detailed", "next_balanced"),
        ("policy_detailed", "policy_shared"),
    ):
        diff = abs(p[a] - y) - abs(p[ref] - y)
        changes = 100 * diff.sum(axis=1) / y.sum(axis=1)
        differences[f"{a}_minus_{ref}"] = {
            "point_pp": round(float(changes.mean()), 5),
            "ci95_pp": paired.interval(trials[a] - trials[ref]),
            "families_improved": int((changes < 0).sum()),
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
    detailed = rows[0][1]["route_balanced"] == 2
    for _, z in rows:
        equal(fast, z["route_fast"] == 2)
        equal(detailed, z["route_balanced"] == 2)
    b = layout(group)[0]

    def describe(mask):
        return han_report.splits(y, p, fast, detailed, b, mask)

    out = describe(np.ones(len(b), dtype=bool))
    if group in GROUPS:
        names, ids, sources = metadata(group)
        out["sources"] = {k: describe(sources == k) for k in sorted(set(sources))}
        out["fields"] = {
            k: describe(names == k)
            for k in sorted(set(names))
            if k not in out["sources"]
        }
        out["paired"] = uncertainty(y, p, ids, sources)
        out["headroom"] = headroom(y, p)
        for lo, hi in (
            (0, 128),
            (128, 2048),
            (2048, 4096),
            (4096, 8191),
            (8191, b.max()),
        ):
            use = (lo < b) & (b <= hi)
            if use.any():
                out.setdefault("lengths", {})[f"{lo + 1}_{hi}"] = describe(use)
        out["by_family"] = {
            PROFILES[i][0]: {
                k: round(float(100 * abs(z[k] - t).sum() / t.sum()), 5) for k in METHODS
            }
            for i, (t, z) in zip(EXACT, rows, strict=True)
        }
    if detailed.any():
        out["routed"] = describe(detailed)
    print(
        group,
        int(fast.sum()),
        {k: round(t["wape"], 3) for k, t in out["methods"].items()},
        flush=True,
    )
    return out, y


def report(stage):
    result = check_frozen()
    tables = {i: result["parameters"][PROFILES[i][0]] for i in EXACT}
    result["validation"] = {g: panel(g, tables)[0] for g in VALIDATE}
    if stage != "validation":
        assert result == json.loads(PRIOR.read_bytes())
        raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        truth, audit = independent_counts(raw, SOURCE, DIR)
        equal(raw, truth)
        result["independent_counts"] = audit
        result["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        masks = [np.array(select(g)) for g in GROUPS]
        assert (np.sum(masks, axis=0) == 1).all()
        for group, use in zip(GROUPS, masks, strict=True):
            result[group], observed = panel(group, tables)
            equal(truth[use][:, EXACT].T, observed)
            result[group]["length_only"] = length_bound.summarize(
                paths(group), truth[use]
            )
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
        raise RuntimeError("Run with validation enabled")
    dest = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
