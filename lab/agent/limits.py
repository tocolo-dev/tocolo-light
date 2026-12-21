"""Hypothetical context budgets. Diagnostic only, with no tuning on test outcomes."""

import numpy as np
import packet_eval
import recheck_truth as labels
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from traces import HERE, REPORT

PLAN = HERE / "LIMITS.md"
OUTPUT = REPORT / "limits"
METHODS = ("before", "chosen", "sampled", "bytes4", "chars4")
BUDGETS = tuple(1 << k for k in range(13, 20))


def affected(mask):
    # Shape is [format, profile, question]. A request is counted only once.
    assert mask.ndim == 3
    return int(mask.any(axis=(0, 1)).sum())


def risk(y, x):
    d = x - y
    rel = 100 * d / y
    worst = np.maximum(-d, 0).max(axis=(0, 1))

    def q(values, percentile):
        return round(float(np.quantile(values, percentile, method="higher")), 6)

    return {
        "issues": y.shape[2],
        "n": y.size,
        "any5": affected(20 * abs(d) > y),
        "any10": affected(10 * abs(d) > y),
        "any_under5": affected(20 * d < -y),
        "any_over5": affected(20 * d > y),
        "any_under512": affected(d <= -512),
        "any_over512": affected(d >= 512),
        "below512": int((d <= -512).sum()),
        "above512": int((d >= 512).sum()),
        "worst_under_p50": int(q(worst, 0.50)),
        "worst_under_p95": int(q(worst, 0.95)),
        "worst_under_p99": int(q(worst, 0.99)),
        "max_under": int(worst.max()),
        "max_over": int(max(0, d.max())),
        "signed_p01": q(rel, 0.01),
        "signed_p50": q(rel, 0.50),
        "signed_p99": q(rel, 0.99),
    }


def decisions(y, x, limit, close):
    selected = (10 * abs(y - limit) <= limit) if close else np.ones_like(y, dtype=bool)
    danger = selected & (y > limit) & (x <= limit)
    rejected = selected & (y <= limit) & (x > limit)
    recheck = selected & (20 * abs(x - limit) <= limit)

    def n(mask):
        return int(mask.sum())

    return {
        "n": n(selected),
        "issues": affected(selected),
        "over_budget": n(selected & (y > limit)),
        "false_accepts": n(danger),
        "false_rejections": n(rejected),
        "affected": affected(danger | rejected),
        "verified": n(recheck),
        "remaining_false_accepts": n(danger & ~recheck),
        "remaining_false_rejections": n(rejected & ~recheck),
        "remaining_issues": affected((danger | rejected) & ~recheck),
    }


def test():
    # At the exact boundary a count fits. Both endpoints of the
    # verification band are inclusive, regardless of the direction.
    y = np.array([[[100, 110, 101, 101, 99, 90, 89]]], dtype="i8")
    x = np.array([[[100, 95, 94, 100, 105, 106, 120]]], dtype="i8")
    r = decisions(y, x, 100, True)
    assert r["n"] == 6 and r["over_budget"] == 3
    assert r["false_accepts"] == 3 and r["false_rejections"] == 2
    assert r["verified"] == 4
    assert r["remaining_false_accepts"] == r["remaining_false_rejections"] == 1
    assert decisions(y, x, 100, False)["remaining_issues"] == 3
    # For relative error the denominator is the true count. The 99 to
    # 105 case exceeds 5% of 99 even though it falls inside the budget band.
    assert risk(y, x)["any5"] == 5
    assert risk(y, x)["any_under5"] == 2
    assert risk(y, x)["any_over5"] == 3


def report():
    assert read(labels.CHOICE)["limits"] == digest(PLAN)
    risks = []
    flags = []
    for panel in labels.PANELS[1:]:
        v = packet_eval.predictions(panel)
        y = v["regular"]
        for method in METHODS:
            risks.append(dict(panel=panel, method=method, **risk(y, v[method])))
            for budget in BUDGETS:
                for close in (False, True):
                    flags.append(
                        dict(
                            panel=panel,
                            method=method,
                            budget=budget,
                            subset="near" if close else "all",
                            **decisions(y, v[method], budget, close),
                        )
                    )
    csv_out("risks.csv", risks, OUTPUT)
    csv_out("budgets.csv", flags, OUTPUT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    test()
    report()
