"""Read the saved budget comparisons without models, NumPy or an internet connection."""

import argparse
import json
from statistics import median

from scorecard import DOCS, LABELS, compare, table

GROUPS = {
    "complex": "confirm",
    "everyday": "everyday",
    "documents": "documents",
    "longform": "longform",
}


def rate(num, den):
    return "—" if den == 0 else f"{100 * num / den:.2f}%"


def show(test, limit=None, band=10):
    data = json.loads((DOCS / "budgets.json").read_bytes())
    g = GROUPS[test]
    cutoffs = data["cutoffs"][g]
    if limit is None:
        limit = cutoffs[0]
    if limit not in cutoffs:
        raise ValueError("Available budgets are " + ", ".join(map(str, cutoffs)))
    panel = data["decisions"][g][str(limit)]
    n = panel["cases"]
    near = panel["near"]
    print(
        f"{test} · {limit:,} raw tokens · {n:,} decisions across {len(data['family_order'])} families"
    )
    print(
        f"{panel['oversized']:,} exceeded the limit. {near:,} were within 25% on either side."
    )
    print(
        "Accept at or below the limit. A miss accepts an oversized input or rejects one that fits."
    )
    print(
        f"Check exactly within ±{band}% of the limit based on the estimate.\n"
        if band
        else "Use the estimate alone.\n"
    )
    rows = []
    for k in data["methods"]:
        d = panel["methods"][k][str(band)]
        rows.append(
            [
                LABELS[k],
                f"{d['accepted_too_large']:,}",
                f"{d['rejected_fits']:,}",
                rate(d["wrong"], n),
                rate(d["wrong_near"], near),
                rate(d["retried"], n),
            ]
        )
    table(
        [
            "Method",
            "Bad accepts",
            "Bad rejects",
            "Miss rate",
            "Near miss rate",
            "Checked",
        ],
        rows,
    )
    print(
        "\nNear miss rate uses only inputs whose exact size is within 25% of the budget."
    )
    print(
        "Checked is the share sent to the exact tokenizer. No band guarantees a hard limit."
    )
    if band and (band != data["timed_band_pct"] or limit != cutoffs[0]):
        return
    runs = data["timings"][g]
    names = {f"{k}_{limit}" if band else k: LABELS[k] for k in data["methods"]}
    names["regular"] = "Always exact"
    results = compare(runs, "regular", names)
    assert results.keys() == names.keys()
    rows = []
    for k, label in names.items():
        v = results[k]
        speed = median(
            r["methods"]["regular"]["ns"] / r["methods"][k]["ns"] for r in runs.values()
        )
        rows.append([label, f"{v['ns']:,.2f}", f"{v['uJ']:.4f}", f"{speed:.1f}×"])
    print(f"\nMeasured Rust costs on {len(runs)} families including all exact checks")
    table(["Method", "ns/call", "CPU J/million", "Speed vs exact"], rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test", choices=tuple(GROUPS), default="documents")
    cli.add_argument(
        "--limit", type=int, help="Token budget, defaults to the timed cutoff"
    )
    cli.add_argument(
        "--band",
        type=int,
        choices=(0, 5, 10, 20),
        default=10,
        help="Retry percentage. Use zero to see the original decisions.",
    )
    args = cli.parse_args()
    try:
        show(args.test, args.limit, args.band)
    except (OSError, ValueError) as error:
        cli.error(str(error))
