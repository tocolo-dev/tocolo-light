"""Replay budget decisions. Caps are test thresholds, never provider limits."""

import agent_counts as ac
from cache_lab import csv_out

LIMITS = (16384, 32768, 65536, 131072)
RESERVES = (0, 1, 2, 5, 10)


def decisions(y, p, budget, reserve):
    # The caller accepts a small estimate and verifies the rest exactly.
    # Strictly separate missed overflows from unnecessary exact checks.
    too_big = y > budget
    accept = 100 * p <= (100 - reserve) * budget
    missed = too_big & accept
    return {
        "decisions": y.size,
        "overflows": int(too_big.sum()),
        "verified": int((~accept).sum()),
        "verified_fits": int((~accept & ~too_big).sum()),
        "missed": int(missed.sum()),
        "largest_missed_tokens": int((y[missed] - budget).max(initial=0)),
    }


def report(source=ac.FIRST):
    rows = []
    for i in ac.MODELS:
        data = ac.read(i, source)
        y = data["truth"]
        for which, methods in (("whole", source.whole), ("append", source.methods)):
            for limit in LIMITS:
                # Count a crossing once. Do not simulate continuing past a
                # known overflow or pretend that an episode was compacted.
                valid = y[:, :-1] <= limit
                for k in methods:
                    pred = data[k]
                    if which == "whole":
                        a, b = y[:, -1], pred[:, -1]
                    else:
                        a, b = y[:, 1:][valid], pred[:, 1:][valid]
                    for reserve in RESERVES:
                        result = decisions(a, b, limit, reserve)
                        if k in ("stream", "regular"):
                            assert result["missed"] == 0
                        rows.append(
                            {
                                "operation": which,
                                "profile": i,
                                "method": k,
                                "budget": limit,
                                "reserve_pct": reserve,
                                **result,
                            }
                        )
    csv_out("budgets.csv", rows, source.output)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    report()
