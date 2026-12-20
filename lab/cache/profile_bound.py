"""A lower bound on worst-profile WAPE when one count must serve all profiles."""

from itertools import combinations

import numpy as np
from cache_lab import PILOT, csv_out
from labels import EXACT, PROFILES
from stand_run import STUDY


def lower_bound(group, truth, profiles):
    # For any estimate e and count vectors a and b, the triangle inequality
    # gives sum |a-b| <= sum |a-e| + sum |b-e|. A worst-profile WAPE of r
    # would bound the right hand side by r * sum(a+b). This is a necessary
    # condition even if the algorithm were given the ground truth in advance.
    candidates = []
    for a, b in combinations(profiles, 2):
        x, y = truth[a], truth[b]
        tokens = int(x.sum() + y.sum())
        distance = int(np.abs(x - y).sum())
        candidates.append(
            {
                "group": group,
                "profiles": len(profiles),
                "left": PROFILES[a][0],
                "right": PROFILES[b][0],
                "left_tokens": int(x.sum()),
                "right_tokens": int(y.sum()),
                "absolute": distance,
                "min_worst_wape": round(100 * distance / tokens, 6),
            }
        )
    return max(candidates, key=lambda r: r["min_worst_wape"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    rows = []
    for group in STUDY.groups:
        truth = {i: STUDY.answers(i, group)["y"] for i in EXACT}
        for panel in (PILOT, EXACT):
            rows.append(lower_bound(group, truth, panel))
    csv_out("profile_bound.csv", rows)
