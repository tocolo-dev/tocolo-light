"""Export aggregate evidence only. No prompts, tokenizer files or per-row results."""

import csv
import json

import numpy as np
from build import HERE, OUT, digest
from labels import EXACT, PROFILES

REPORT = HERE / "results"
PRIMARY = (
    "five",
    "single",
    "specialized",
    "hybrid",
    "precise",
    "selective",
    "sel",
    "balanced",
    "dual",
    "edit",
)
COMPARISONS = (
    "five",
    "single",
    "specialized",
    "hybrid",
    "precise",
    "selective",
    "sel",
    "bytes4",
)
DRAWS = 4000


def write_json(name, obj):
    REPORT.mkdir(exist_ok=True)
    (REPORT / name).write_text(
        json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def write_csv(name, rows):
    REPORT.mkdir(exist_ok=True)
    with (REPORT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(y, z):
    err = z - y
    a = np.abs(err)
    large = y >= 20
    pct = a[large] / y[large]
    return {
        "wape": round(100 * float(a.sum()) / int(y.sum()), 5),
        "bias": round(100 * float(err.sum()) / int(y.sum()), 5),
        "mae_tokens": round(float(a.mean()), 5),
        "p95_tokens": int(np.quantile(a, 0.95, method="higher")),
        "max_tokens": int(a.max()),
        "exact_pct": round(float(100 * np.mean(a == 0)), 4),
        "within_one_pct": round(float(100 * np.mean(a <= 1)), 4),
        "n20": int(large.sum()),
        "within5_pct_20plus": round(float(100 * np.mean(pct <= 0.05)), 4)
        if pct.size
        else None,
        "p95_pct_20plus": round(float(100 * np.quantile(pct, 0.95)), 4)
        if pct.size
        else None,
        "under10_pct_20plus": round(
            float(100 * np.mean(10 * z[large] < 9 * y[large])), 4
        )
        if pct.size
        else None,
    }


def bootstrap(name, all_y, counts, ids, comparisons):
    # Draw source IDs, preserving paired outputs and the entire model panel.

    def key(row):
        group, number = row
        if name == "commands":
            return str(number)
        if name == "mixed":
            group = {"dialogue": "chat", "reply": "chat", "user": "chat"}.get(
                group, group.split("_")[0]
            )
        return f"{group}/{number}"

    clusters, inverse = np.unique([key(row) for row in ids], return_inverse=True)

    def pool(a):
        return np.bincount(inverse, weights=a.sum(axis=0))

    num = np.stack([pool(abs(counts[k] - all_y)) for k in comparisons])
    den = pool(all_y)
    rng = np.random.default_rng(793541 + len(ids))
    estimates = []
    for _ in range(DRAWS // 100):
        draw = rng.integers(len(clusters), size=(100, len(clusters)), dtype=np.int32)
        estimates.append(100 * num[:, draw].sum(axis=2) / den[draw].sum(axis=1))
    rows = np.concatenate(estimates, axis=1)

    def ci(a):
        return np.round(np.quantile(a, [0.025, 0.975]), 5).tolist()

    return {
        "clusters": len(clusters),
        "draws": DRAWS,
        "wape_ci95": {k: ci(row) for k, row in zip(comparisons, rows, strict=True)},
        comparisons[0] + "_minus_baseline_pp_ci95": {
            k: ci(rows[0] - row)
            for k, row in zip(comparisons, rows, strict=True)
            if k != comparisons[0]
        },
    }


def assignment(tag, *, shortlist=None):
    folder = OUT / tag
    repeat = tag in ("repeat", "short", "contexts")
    comparisons = (
        ("tier", "five", "six", "sel", "specialized", "bytes4")
        if repeat
        else COMPARISONS
    )
    if tag in ("short", "contexts"):
        assert shortlist
        comparisons = shortlist
    prefix = tag + "_" if repeat else ""
    manifest = json.loads((folder / "manifest.json").read_bytes())
    ids = (0,) if tag == "by_size" else EXACT
    archives = [np.load(folder / f"{i}.npz") for i in ids]
    edges = archives[0]["slices"]
    for a in archives:
        np.testing.assert_array_equal(edges, a["slices"])
    totals = []
    cells = []
    intervals = {}
    stress = {}
    hazards = []
    model_blind = []
    risks = []
    # One contiguous panel per model in each archive. Cache only this panel
    # for large validation runs. Every row retains its individual denominator.
    for j, g in enumerate(manifest["groups"]):
        span = slice(edges[j], edges[j + 1])
        name = g.removeprefix("test_").removeprefix("repeat_").removeprefix("short_")

        def load(k, span=span):
            return np.stack([a[k][span] for a in archives])

        y = load("y")
        print(tag, name, y.shape, flush=True)
        if "universal" in manifest["methods"] and len(ids) > 1:
            # Allow a hypothetical model-blind estimator to see all labels
            # for the current input. The median minimizes total absolute
            # deviations when each profile is tested once on this input.
            median = np.median(y, axis=0).astype(np.int64)
            model_blind.append(
                {
                    "stage": tag,
                    "group": name,
                    "profiles": len(ids),
                    "min_possible_wape": metrics(y, np.broadcast_to(median, y.shape))[
                        "wape"
                    ],
                    "universal_wape": metrics(y, load("universal"))["wape"],
                    "profiles_agree_pct": round(
                        float(100 * np.mean(np.ptp(y, axis=0) == 0)), 4
                    ),
                }
            )
        known = {}
        for k in manifest["methods"]:
            z = load(k)
            if k in ("fallback", "fallback1024"):
                assert totals[-1]["method"] == (
                    "sampled" if k == "fallback" else "sample1024"
                )
                totals[-1]["fallbacks"] = int(z.sum())
                continue
            if (tag == "heldout" or repeat) and k in comparisons:
                known[k] = z
            details = metrics(y, z)
            if g == "edits":
                diff = (z - y).reshape(len(ids), -1, 4)
                change = np.abs(diff[:, :, 1:] - diff[:, :, :1])
                stress[k] = {
                    "n": change.size,
                    "mae": round(float(change.mean()), 5),
                    "p99": int(np.quantile(change, 0.99, method="higher")),
                    "max": int(change.max()),
                }
            if g in ("everyday", "longform", "reserve_cmd") and k in PRIMARY + (
                "bytes4",
                "chars4",
            ):
                # Construct a hard decision very close to each truth, with
                # the same 10% fallback interval as the Rust screening worker.
                valid = y > 0
                hazards.append(
                    {
                        "group": name,
                        "method": k,
                        "rows": int(valid.sum()),
                        "wrong_accept_one_below": int(
                            (valid & (10 * z <= 9 * (y - 1))).sum()
                        ),
                        "wrong_reject_exact_fit": int(
                            (valid & (10 * z > 11 * y)).sum()
                        ),
                    }
                )
            errors = np.abs(z - y).sum(axis=1)
            den = y.sum(axis=1)
            ok = 20 * errors <= den
            totals.append(
                {
                    "group": name,
                    "method": k,
                    "strings": y.shape[1],
                    "evaluations": y.size,
                    "reference_tokens": int(y.sum()),
                    **details,
                    "profiles_at_most5": int(ok.sum()),
                    "worst_profile": PROFILES[ids[int(np.argmax(errors / den))]][0],
                    "worst_wape": round(float(100 * (errors / den).max()), 5),
                    "fallbacks": None,
                }
            )
            if tag != "by_size":
                for ix, i in enumerate(ids):
                    cells.append(
                        {
                            "group": name,
                            "profile": PROFILES[i][0],
                            "method": k,
                            "absolute_error": int(errors[ix]),
                            "tokens": int(den[ix]),
                            "wape": round(float(100 * errors[ix] / den[ix]), 6),
                            "at_most5": int(ok[ix]),
                        }
                    )
        if tag == "heldout" or repeat:
            source_dir = {
                "heldout": "reserve",
                "repeat": "replication",
                "short": "short_inputs",
                "contexts": "context_inputs",
            }[tag]
            sources = json.loads((OUT / source_dir / f"{name}-ids.json").read_bytes())
            intervals[name] = bootstrap(name, y, known, sources, comparisons)
            category = np.array([row[0] for row in sources])
            for k in (
                comparisons
                if repeat
                else ("five", "sel", "specialized", "hybrid", "selective", "bytes4")
            ):
                diff = known[k] - y
                worst = np.unravel_index(abs(diff).argmax(), y.shape)
                risks.append(
                    {
                        "group": name,
                        "method": k,
                        "evaluations": y.size,
                        "more_than_5pct": int(np.sum(20 * abs(diff) > y)),
                        "more_than_10pct": int(np.sum(10 * abs(diff) > y)),
                        "under_by_more_than_10pct": int(np.sum(-10 * diff > y)),
                        "worst_abs_source": category[worst[1]],
                        "worst_abs_profile": PROFILES[ids[worst[0]]][0],
                        "worst_abs_reference": int(y[worst]),
                        "worst_abs_estimate": int(known[k][worst]),
                        "max_under": int(-diff.min(initial=0)),
                        "max_over": int(diff.max(initial=0)),
                    }
                )
    for a in archives:
        a.close()
    write_csv(tag + ".csv", totals)
    if cells:
        write_csv(tag + "_families.csv", cells)
    if model_blind:
        write_csv(tag + "_blind.csv", model_blind)
    if risks:
        write_csv(prefix + "tails.csv", risks)
    if intervals:
        write_json(prefix + "uncertainty.json", intervals)
    if hazards:
        write_csv("limits.csv", hazards)
    if stress:
        write_json("changes.json", stress)


def main():
    if not __debug__:
        raise RuntimeError("Use checks")
    for stage in ("validation", "by_size", "heldout"):
        assignment(stage)
    write_json(
        "coefficients.json",
        {p.name: digest(p) for p in sorted((OUT / "distilled").glob("front-4-*.bin"))},
    )


if __name__ == "__main__":
    main()
