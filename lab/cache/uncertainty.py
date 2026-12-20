"""Post-run sensitivity of the eighth draw to which texts were selected."""

import json

import numpy as np
from balance import STUDY
from balance_inputs import LARGE, path
from cache_lab import REPORT, json_out
from labels import EXACT

METHODS = ("pair128", "recentered", "half")
SEED = 672021
DRAWS = 4000


def sample(group, rng):
    # Keep all methods and profiles of a text paired in every resample.
    panels = [STUDY.answers(i, group) for i in EXACT]
    y = np.stack([p["y"] for p in panels], axis=1)
    n = len(y)
    ids = json.loads(path(group, True).read_bytes())
    assert len({tuple(k) for k in ids}) == len(ids) == n
    assert (y >= 20).all()
    delta = np.stack(
        [np.stack([p[k] - p["y"] for p in panels], axis=1) for k in METHODS], axis=1
    )
    under = 10 * delta < -y[:, None, :]
    # Include the observed data as row zero and check it against the
    # separately generated summary. The intervals use only bootstrap rows.
    ix = rng.integers(n, size=(DRAWS, n), dtype=np.int32)
    ix += n * np.arange(DRAWS, dtype=np.int32)[:, None]
    freq = np.bincount(ix.ravel(), minlength=n * DRAWS).reshape(DRAWS, n)
    weights = np.vstack((np.ones((1, n)), freq))
    denominator = (weights @ y.astype("f8"))[:, None, :]

    def relative(values):
        totals = weights @ values.reshape(n, -1).astype("f8")
        return 100 * np.abs(totals.reshape(-1, len(METHODS), len(EXACT))) / denominator

    return (
        relative(np.abs(delta)),
        relative(delta),
        weights @ under.sum(axis=2).astype("f8"),
        under.any(axis=2),
    )


def interval(values):
    return np.round(np.quantile(values[1:], (0.025, 0.975)), 6).tolist()


def report():
    rng = np.random.default_rng(SEED)
    panels = [sample(g, rng) for g in LARGE]
    any_under = np.concatenate([p[3] for p in panels])
    n = len(any_under)
    metrics = {
        "mean_wape": np.concatenate([p[0] for p in panels], axis=2).mean(axis=2),
        "median_abs_bias": np.median(
            np.concatenate([p[1] for p in panels], axis=2), axis=2
        ),
        "under10_pct": 100 * sum(p[2] for p in panels) / (n * len(EXACT)),
    }
    result = {"draws": DRAWS, "seed": SEED, "texts": n, "methods": {}}
    for j, k in enumerate(METHODS):
        values = {
            "texts_with_large_undercount": int(any_under[:, j].sum()),
            "new_vs_pair128": int((any_under[:, j] & ~any_under[:, 0]).sum()),
            "avoided_vs_pair128": int((any_under[:, 0] & ~any_under[:, j]).sum()),
        }
        for name, stat in metrics.items():
            values[name] = {
                "observed": round(float(stat[0, j]), 6),
                "ci95": interval(stat[:, j]),
                "minus_pair128_pp_ci95": interval(stat[:, j] - stat[:, 0]),
            }
        result["methods"][k] = values
    json_out(REPORT / "balance_uncertainty.json", result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    report()
