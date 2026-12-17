"""Test how much supervision is needed to adapt an existing estimator to a route."""

import argparse
import random

import numpy as np
from audit_runner import EXACT, PROXIES, table_paths
from boundary_fit import write
from boundary_labels import OUT
from boundary_profiles import OTHER, PROFILES_USED
from boundary_report import export
from command_fit import calibration
from delta_fit import residual_fit
from language_fit import dual
from profiles import PROFILES
from scipy.optimize import nnls

GROUPS = (PROXIES, PROFILES_USED, OTHER)
MANIFEST = OUT / "route-mixtures.json"
SCALE = 1 << 16
TRI = 1 << 24
PROBES = 512


def coefficients(counts, target, candidates):
    """Fit nonnegative weights from count pairs, excluding the target estimator."""
    assert target not in candidates and len(set(candidates)) == len(candidates)
    x = counts[:, candidates].astype(np.float64)
    y = counts[:, target].astype(np.float64)
    assert np.all(x >= 0) and np.all(y >= 0) and y.sum() > 0
    nearest = candidates[int(np.abs(x - y[:, None]).sum(axis=0).argmin())]
    w = (5 + x.mean(axis=1)) ** -0.7
    a = nnls(x * w[:, None], y * w)[0]
    coeff = np.rint(a * SCALE).astype(np.int64)
    # Defend the i32 accumulator used during offline materialization.
    assert 0 < sum(coeff) < (1 << 20)
    return nearest, {i: int(k) for i, k in zip(candidates, coeff, strict=True) if k}


def combine(arrays, coeff, center):
    """Blend integer rates and quantize once. Tags do not go through this code."""
    buf = np.zeros(arrays[next(iter(coeff))].shape, dtype=np.int32)
    for i, weight in coeff.items():
        buf += (arrays[i].astype(np.int32) - center) * weight
    rounded = (buf + SCALE // 2) // SCALE + center
    if center:
        return np.clip(rounded, 0, 255).astype("u1")
    return np.clip(rounded, -128, 127).astype("i1")


def donors():
    tri, four, delta = {}, {}, {}
    tags = None
    for i in EXACT:
        fixed, extra = table_paths(i)
        pair = np.fromfile(fixed, "u1")
        tail = np.fromfile(extra, "u1").reshape(-1, 2)
        assert len(pair) == TRI + (1 << 20) and len(tail) == 1 << 21
        tri[i] = pair[:TRI]
        four[i] = pair[TRI:].view("i1")
        if tags is None:
            tags = tail[:, 0]
        else:
            # All families were fitted on the same contexts.
            np.testing.assert_array_equal(tags, tail[:, 0])
        delta[i] = tail[:, 1].view("i1")
    return tri, four, tags, delta


def blend(data, check):
    texts, totals, _ = data
    # Select by byte length and deterministic random index only. Do not
    # consult any label or validation error in choosing the prompts.
    pool = [j for j, s in enumerate(texts) if 32 <= len(s) <= 256]
    indices = random.Random(4756).sample(pool, PROBES)
    selected = totals[indices]
    tri, four, tags, delta = donors()
    routes = {}
    for i, (family, _, _) in enumerate(PROFILES):
        candidates = tuple(j for j in EXACT if j != i)
        nearest, coeff = coefficients(selected, i, candidates)
        routes[family] = {
            "nearest": PROFILES[nearest][0],
            "q16": {PROFILES[j][0]: c for j, c in coeff.items()},
        }
        main = combine(tri, coeff, 64).tobytes() + combine(four, coeff, 0).tobytes()
        extra = np.column_stack((tags, combine(delta, coeff, 0).view("u1"))).tobytes()
        write("blend-corrected", family, main, check)
        write("blend-delta", family, extra, check)
    export(MANIFEST, {"probes": PROBES, "families": routes}, check)


def train(tasks, check):
    data, _ = calibration()
    assert len(data[0]) == 785258
    assert sorted(i for g in GROUPS for i in g) == list(range(len(PROFILES)))
    # Withhold span masks, including for the 19 verifiable controls.
    for task in tasks:
        if task == "counts":
            dual(data, None, check, True, prefix="proxy", groups=GROUPS)
        elif task == "delta":
            residual_fit(data, None, check, base="proxy", prefix="proxy", groups=GROUPS)
        elif task == "blend":
            blend(data, check)
        else:
            raise ValueError(task)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("counts", "delta", "blend"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(args.tasks, args.check)
