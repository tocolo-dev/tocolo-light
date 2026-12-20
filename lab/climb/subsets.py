"""Post-hoc sensitivity of collection totals to batch size and composition.

Keep paired draws across profiles and methods. Each batch is an independent
sample without replacement from the named finite collection. This is not a
test of new sources. Also group the first test by its original source.
"""

import json

import numpy as np
from accuracy import write_csv
from build import OUT
from corpus import CONTROL, EXACT, GROUPS, data

SEED = 751999
DRAWS = 1024


def summarize(group, kind, name, indices, counts):
    # Rows of indices are batches. The inner sum is across the included texts.
    def totals(k):
        return np.stack([v[indices].sum(axis=1) for v in counts[k]])

    y = totals("y")
    assert np.all(y > 0)
    for method in CONTROL.raw:
        errors = 100 * (totals(method) - y) / y
        absolute = abs(errors)
        yield {
            "group": group,
            "selection": kind,
            "source": name,
            "n": indices.shape[1],
            "draws": len(indices),
            "profiles": len(EXACT),
            "method": method,
            "mean_signed_pct": round(float(errors.mean()), 6),
            "median_abs_pct": round(float(np.median(absolute)), 6),
            "p95_abs_pct": round(float(np.quantile(absolute, 0.95)), 6),
            "max_abs_pct": round(float(absolute.max()), 6),
            "within_5pct": round(float(100 * np.mean(absolute <= 5)), 4),
        }


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for group in GROUPS:
        counts = data(group, EXACT, CONTROL)
        n = counts["y"].shape[1]
        for size in (16, 64, 256, 1024):
            if size >= n:
                continue
            batch = np.array([rng.choice(n, size, replace=False) for _ in range(DRAWS)])
            rows.extend(summarize(group, "random", "", batch, counts))
        if group.startswith("test_"):
            path = OUT / "reserve" / (group.removeprefix("test_") + "-ids.json")
            sources = np.array([k for k, _ in json.loads(path.read_bytes())])
            assert len(sources) == n
            for source in np.unique(sources):
                subset = np.flatnonzero(sources == source)[None, :]
                rows.extend(summarize(group, "source", source, subset, counts))
    write_csv("subsets.csv", rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    main()
