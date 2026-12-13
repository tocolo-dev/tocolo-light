"""Shared accounting for local counts paired with comparable observations.

Rates are fractions. Only the relative measures exclude zero denominators.
Signed differences between anchored probes are not absolute token counts.
"""

import hashlib
import json
from collections import defaultdict
from statistics import median


def differences(errors):
    """Summarize signed errors (local minus observed), including anchored deltas."""
    n = len(errors)
    absolute = sorted(map(abs, errors))
    misses = sorted(max(0, -e) for e in errors)
    # Nearest-rank percentile, including zeros. Fewer than 20 cases use the maximum.
    index = (95 * n - 1) // 100
    total = sum(absolute)
    return {
        "cases": n,
        "matches": errors.count(0),
        "within_one": sum(e <= 1 for e in absolute),
        "under": sum(e < 0 for e in errors),
        "max_under": misses[-1] if n else None,
        "under_p95": misses[index] if n else None,
        "max_abs": absolute[-1] if n else None,
        "mean_abs": total / n if n else None,
        "p95_absolute_error": absolute[index] if n else None,
        "total_absolute_error": total,
        "signed_error": sum(errors),
    }


def agreement(pairs):
    """Score nonnegative (local, observed) token counts without rounding the cutoff."""
    errors = []
    relative = []
    within = total = 0
    for local, observed in pairs:
        if (
            type(local) is not int
            or type(observed) is not int
            or min(local, observed) < 0
        ):
            raise ValueError("expected nonnegative integer token counts")
        error = local - observed
        errors.append(error)
        total += observed
        if observed:
            relative.append(abs(error) / observed)
            within += 500 * abs(error) <= observed
    result = differences(errors)
    result.update(
        observed_tokens=total,
        positive_observations=len(relative),
        within_0_2_percent=within,
        median_absolute_relative_error=median(relative) if relative else None,
        wape=result["total_absolute_error"] / total if total else None,
    )
    return result


def breakdown(rows):
    """Group (quality, local, observed) by the local claim and by reference size."""
    quality = defaultdict(list)
    size = defaultdict(list)
    for claim, local, observed in rows:
        quality[claim].append((local, observed))
        size["under_500" if observed < 500 else "at_least_500"].append(
            (local, observed)
        )
    return {
        "by_quality": {k: agreement(v) for k, v in sorted(quality.items())},
        "by_observed_length": {k: agreement(v) for k, v in sorted(size.items())},
    }


def observed_digest(counts):
    """Commit to prompt names and their measured counts before scoring."""
    raw = json.dumps(counts, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def metrics(pairs):
    """Retain the field names used in release history."""
    stats = agreement(pairs)
    stats["n"] = stats.pop("cases")
    stats["mae"] = stats.pop("mean_abs")
    stats["under_max"] = stats.pop("max_under")
    stats["under_fraction"] = stats["under"] / stats["n"]
    return stats


def diagnostic_summary(pairs, baseline):
    """Reproducible release statistics from a frozen set of raw-text probes."""
    current = defaultdict(list)
    previous = defaultdict(list)
    changes = []
    for name, (local, observed) in sorted(pairs.items()):
        group = workload(name)
        current[group].append((local, observed))
        old = baseline[name]
        previous[group].append((old, observed))
        if local != old:
            changes.append(
                {
                    "prompt": name,
                    "current": local,
                    "baseline": old,
                    "observed": observed,
                }
            )
    workloads = {k: metrics(v) for k, v in current.items()}
    review = [
        k
        for k in workloads
        if workloads[k]["under_p95"] > metrics(previous[k])["under_p95"]
    ]
    return {
        "summary": metrics(pairs.values()),
        "workloads": workloads,
        "p95_regressions": review,
        "changes": changes,
    }


def workload(name):
    if name.startswith(
        (
            "py-",
            "json",
            "html",
            "regex",
            "camel",
            "snake",
            "base64",
            "hex",
            "uuid",
            "url",
        )
    ):
        return "code and structured"
    if name.startswith(("spaces", "tabs", "newlines", "mixed-ws", "digits", "float")):
        return "numbers and whitespace"
    if name.startswith(("en-", "rare-word", "repeat-tok")):
        return "English and repetition"
    return "multilingual and symbols"
