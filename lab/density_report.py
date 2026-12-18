"""Read paired controls, validate every score and audit per-process measurements."""

import argparse
import functools
import json

import density_benchmark as suite
import family_timing
import numpy as np
import policy_report
from boundary_report import export
from density_benchmark import CONTROLS, DIR, EXACT, GROUPS, JOBS, OPS, previous
from energy import digest
from guard_report import scores
from language_report import read_predictions
from profiles import PROFILES, ROOT

SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/density.json"
equal = np.testing.assert_array_equal


@functools.cache
def sizes(g):
    return np.asarray(
        [len(s.encode()) for f in suite.paths(g) for s in json.loads(f.read_bytes())]
    )


@functools.cache
def prior():
    return json.loads(previous.FROZEN.read_bytes())["parameters"]


def reference(g, i, tables, files):
    y, old = policy_report.reference(g, i, prior()[PROFILES[i][0]], files)
    data = read_predictions(DIR / f"{g}-{i}.bin", OPS, tables, files, len(y)).astype(
        np.int64
    )
    assert (data <= sizes(g)).all()
    v = dict(zip(OPS, data, strict=True))
    for name in CONTROLS:
        equal(v[name], old[name])
    equal(v["scalar512"], v["vector512"])
    for cap in (512, 1024, 2048):
        keys = [f"narrow{cap}", f"vector{cap}"]
        if cap <= 1024:
            keys += [f"paired{cap}", f"high{cap}"]
        if cap == 512:
            keys += ["coarse", "vector512x8", "paired512x8"]
        use = sizes(g) <= cap + 4
        for k in keys:
            equal(v[k][use], v["next_fast"][use])
    return y, v


def summarize(g, tables):
    files = {p.name: digest(p) for p in suite.paths(g)}
    data = [reference(g, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in data])
    preds = {k: np.stack([p[k] for _, p in data]) for k in OPS}
    result = {
        "texts": len(y[0]),
        "methods": {k: scores(y, z) for k, z in preds.items()},
    }
    result["by_family"] = {
        PROFILES[i][0]: {
            k: round(100 * float(abs(z - t).sum() / t.sum()), 5) for k, z in p.items()
        }
        for i, (t, p) in zip(EXACT, data, strict=True)
    }
    affected = {}
    for k, cap in (
        ("vector512", 512),
        ("vector512x8", 512),
        ("vector1024", 1024),
        ("vector2048", 2048),
        ("paired512", 512),
        ("paired512x8", 512),
        ("paired1024", 1024),
        ("high512", 512),
        ("high1024", 1024),
    ):
        use = sizes(g) > cap + 4
        if not use.any():
            continue
        truth = y[:, use]
        estimates = preds[k][:, use]
        baseline = preds[f"narrow{cap}"][:, use]
        delta = abs(estimates - truth) - abs(baseline - truth)
        affected[k] = {
            "texts": int(use.sum()),
            "plain": scores(truth, baseline),
            "adjusted": scores(truth, estimates),
            "families_improved": int((delta.sum(axis=1) < 0).sum()),
            "closer": int((delta < 0).sum()),
            "further": int((delta > 0).sum()),
        }
    result["affected"] = affected
    print(g, {k: round(v["wape"], 3) for k, v in result["methods"].items()}, flush=True)
    return result


def report(full):
    data = suite.check_frozen()
    tables = {i: data["parameters"][PROFILES[i][0]] for i in EXACT}
    data["validation"] = {g: summarize(g, tables) for g in GROUPS}
    if full:
        assert data == json.loads(SCORES.read_bytes())
        data.update(family_timing.measure(suite, JOBS, tables, reference))
        assert data["executable"] == data["timing_protocol"]["executable"]
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    out = args.stage == "report"
    export(REPORT if out else SCORES, report(out), args.check)
