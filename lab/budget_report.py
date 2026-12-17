"""How often does the estimate put a request on the wrong side of a budget?"""

import argparse
import itertools
import json
import random

import budget_benchmark as suite
import family_timing
import latency
import numpy as np
import policy_report
from boundary_count import EXACT
from boundary_report import export, validate
from budget_benchmark import BASE, DIR, EXE, JOBS, LIMITS, REPRESENTATIVE, WIDTHS
from energy import PROCESSES, ROUNDS, digest, put, worker
from panel_references import model
from profiles import PROFILES, ROOT

SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/budgets.json"
SEED = 9030539
equal = np.testing.assert_array_equal


def band(estimate, limit, pct):
    # Zero denotes no retries, even when the estimate equals the limit.
    assert limit > 0 and 0 <= pct <= 100
    return (pct != 0) & (100 * abs(estimate - limit) <= pct * limit)


def mistakes(y, z, limit, window):
    """Report false accepts, false rejections and retries. Exact sizes fit."""
    oversized = y > limit
    accepted = z <= limit
    near = band(y, limit, 25)
    retry = band(z, limit, window)
    over = oversized & accepted & ~retry
    lost = ~oversized & ~accepted & ~retry
    wrong = over | lost
    equal(wrong, (np.where(retry, y, z) > limit) != oversized)
    return {
        "retried": int(retry.sum()),
        "wrong": int(wrong.sum()),
        "accepted_too_large": int(over.sum()),
        "rejected_fits": int(lost.sum()),
        "worst_excess": int(y[over].max() - limit) if over.any() else 0,
        "wrong_near": int((near & wrong).sum()),
        "retried_near": int((near & retry).sum()),
        "wrong_by_family": [int(n) for n in wrong.sum(axis=1)],
    }


def reference(g, i, sha, files):
    y, p = policy_report.reference(g, i, sha, files)
    limit = LIMITS[g][0]
    expected = {k: p[k] for k in BASE}
    for k in BASE:
        expected[f"{k}_{limit}"] = np.where(band(p[k], limit, 10), y, p[k])
    return y, expected


def accuracy(g, snap):
    rows = [
        reference(g, i, snap["parameters"][PROFILES[i][0]], snap["inputs"][g])
        for i in EXACT
    ]
    y = np.stack([t for t, _ in rows])
    pred = {k: np.stack([p[k] for _, p in rows]) for k in BASE}
    results = {}
    for limit in LIMITS[g]:
        variants = {}
        for k, z in pred.items():
            widths = {str(pct): mistakes(y, z, limit, pct) for pct in WIDTHS}
            for a, b in itertools.pairwise(WIDTHS):
                before, after = widths[str(a)], widths[str(b)]
                assert before["wrong"] >= after["wrong"]
                assert before["retried"] <= after["retried"]
            variants[k] = widths
        results[str(limit)] = {
            "cases": int(y.size),
            "oversized": int((y > limit).sum()),
            "near": int(band(y, limit, 25).sum()),
            "methods": variants,
        }
    return results


def capture(g, i, targets, file, seed):
    rng = random.Random(seed)
    with worker(str(EXE), ["--latency", *suite.paths(g)], "exact:" + model(i)) as (
        _,
        n,
        command,
    ):
        assert n == len(targets["regular"])
        data = {k: [] for k in targets}
        for j in range(ROUNDS + 1):
            order = list(targets)
            rng.shuffle(order)
            state = rng.randrange(1, 1 << 64)
            for k in order:
                values = np.asarray(command(k, state), dtype=np.int64)
                assert values.shape == (n, 2)
                equal(values[:, 0], targets[k])
                if j:
                    data[k].append(values[:, 1])
    with file.open("wb") as f:
        np.savez(f, **data)


def individual(g, i, snap, measure, resume):
    family = PROFILES[i][0]
    b = policy_report.layout(g)[0]
    runs = {}
    for idx in range(PROCESSES):
        path = suite.runfile(g, i, idx)
        batch = json.loads(path.read_bytes())
        validate(
            batch,
            g,
            "exact:" + model(i),
            idx,
            snap["inputs"][g],
            snap["parameters"][family],
            suite.timed(g),
        )
        assert batch["executable"] == snap["executable"]
        targets = {"floor": [0] * len(b), **batch["counts"]}
        file = DIR / f"latency-{g}-{i}-{idx}.npz"
        meta = file.with_suffix(".json")
        seed = SEED + idx
        tags = {
            "seed": seed,
            "rounds": ROUNDS,
            "batch": digest(path),
            "frozen": digest(suite.FROZEN),
        }
        if measure and not (resume and file.exists() and meta.exists()):
            print("Single requests", g, family, idx, flush=True)
            capture(g, i, targets, file, seed)
            put(meta, json.dumps({**tags, "sha256": digest(file)}).encode())
        assert json.loads(meta.read_bytes()) == {**tags, "sha256": digest(file)}
        with np.load(file, allow_pickle=False) as vals:
            assert vals.files == list(targets)
            for k in targets:
                z = vals[k]
                assert z.shape == (ROUNDS, len(b))
                assert z.dtype == np.int64 and (z >= 0).all()
                runs.setdefault(k, []).append(z)
    return {
        "all": latency.summarize(runs, b >= 0),
        **{
            k: latency.summarize(runs, use)
            for k, use in latency.length_bins(b).items()
            if use.sum() >= 100
        },
    }


def profiles(g, snap, measure, resume):
    families = {
        PROFILES[i][0]: individual(g, i, snap, measure, resume) for i in REPRESENTATIVE
    }
    return {"families": families, "median": latency.typical(families)}


def report(stage, measure, resume):
    snap = suite.check_frozen()
    original = json.loads(policy_report.REPORT.read_bytes())
    assert all(
        original[k] == v
        for k, v in json.loads(suite.policy.FROZEN.read_bytes()).items()
    )
    out = {
        **snap,
        "family_order": [PROFILES[i][0] for i in EXACT],
        "prior_report": digest(policy_report.REPORT),
        "decisions": {g: accuracy(g, snap) for g in LIMITS},
    }
    if stage == "report":
        assert out == json.loads(SCORES.read_bytes())
        tables = {i: snap["parameters"][PROFILES[i][0]] for i in REPRESENTATIVE}
        out.update(family_timing.measure(suite, JOBS, tables, reference))
        assert out["timing_protocol"]["executable"] == snap["executable"]
        out["latency_protocol"] = {
            "seed": SEED,
            "units": "ns",
            "quantile": "higher",
            "rotations": ROUNDS,
            "processes": PROCESSES,
        }
        out["latency"] = {g: profiles(g, snap, measure, resume) for g in LIMITS}
    assert suite.check_frozen() == snap
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("scores", "report"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--measure", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.measure and (args.check or args.stage != "report"):
        cli.error("Measure only when creating a full report")
    export(
        SCORES if args.stage == "scores" else REPORT,
        report(args.stage, args.measure, args.resume),
        args.check,
    )
