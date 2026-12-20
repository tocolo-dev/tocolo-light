"""Use only the known raw prefix to estimate the session's counting bias."""

import json
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import grid
import numpy as np
from build import digest
from cache_lab import LAB, csv_out
from labels import PROFILES
from traces import HERE, REPORT, STEPS, episodes
from truth import MODELS

POLICIES = {
    "scan": (),
    "128x32": (4096, 32, "middle"),
    "32x128": (4096, 128, "middle"),
    "32x64": (2048, 64, "middle"),
    "128x8s": (1024, 8, "strata"),
    "16x64": (1024, 64, "middle"),
    "16x32s": (512, 32, "strata"),
}


def adjust(predicted, base, estimate, denom):
    # Move partway from factor 1 to base/estimate. Limit the prior's
    # influence by capping the original ratio at 2. Leave integer rounding
    # until the final conversion at each step.
    if not denom:
        return predicted
    factor = (denom - 1) * estimate + np.minimum(base, 2 * estimate)
    divisor = denom * estimate
    return base + ((predicted - base) * factor + divisor // 2) // divisor


def panels(i, geo):
    counts = ac.read(i)
    y = counts["truth"]
    seed = y[:, 0, None]
    center = LAB / "center" / "packs" / (PROFILES[i][0] + ".tlp")
    assert (
        digest(center)
        == json.loads((HERE.parent / "cache/center_packs.json").read_bytes())[
            center.name
        ]
    )
    for k, path in (("original", None), ("adjusted", center)):
        plans = {key: grid.prepare(i, v, path) for key, v in geo.items()}

        def est(p, name, plans=plans):
            return grid.predict(plans[p], y, p, *POLICIES[name])

        seeds = {
            name: est("seed", name)[:, None] for name in ("scan", "32x64", "128x32")
        }
        n = plans["seed"][0]
        cap = np.where(n < 32768, 4096, np.where(n < 131072, 8192, 16384))
        seeds["pair"] = grid.predict(plans["seed"], y, "seed", cap)[:, None]
        if path is None:
            for method in ("pair", "scan"):
                np.testing.assert_array_equal(
                    seeds[method].ravel(), counts[method][:, 0]
                )
        for method in POLICIES:
            whole = est("whole", method)
            yield {
                "profile": i,
                "pack": k,
                "operation": "whole",
                "method": method,
                "base": "",
                "denominator": "",
                **ac.stats(y[:, -1], whole),
            }
            predicted = est("advance", method)
            assert predicted.shape[1] == STEPS
            if method == "scan" and path is None:
                np.testing.assert_array_equal(predicted, counts["rolling"][:, 1:])
            for source, p in seeds.items():
                for denom in (0, 1, 2, 4) if source == "scan" else (1, 2, 4):
                    revised = adjust(predicted, seed, p, denom)
                    yield {
                        "profile": i,
                        "pack": k,
                        "operation": "advance",
                        "method": method,
                        "base": source if denom else "none",
                        "denominator": denom,
                        **ac.stats(np.diff(y), np.diff(revised, prepend=seed, axis=1)),
                    }


def main():
    data = episodes()
    geometry = {op: grid.points(data, op) for op in ("whole", "seed", "advance")}
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        rows = pool.map(lambda i: list(panels(i, geometry)), MODELS)
        csv_out("prefix.csv", [x for profile in rows for x in profile], REPORT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
