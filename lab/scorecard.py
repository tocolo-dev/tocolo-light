"""Compare saved Rust and client measurements without a compiler, tokenizer or corpus."""

import argparse
import json
from math import floor, log10
from pathlib import Path
from statistics import mean, median

DOCS = Path(__file__).resolve().parents[1] / "docs"
TESTS = {
    "complex": ("confirm", "confirm", "Math, API fragments and emoji"),
    "documents": ("documents", "documents", "Intact LongBench contexts"),
    "short": ("quad", "field", "Programming, SQL and translations"),
    "technical": ("confirm", "practical", "Technical prompts"),
    "mixed": ("confirm", "transfer", "Mixed prompts"),
    "sql": ("confirm", "syntax", "SQL and science"),
    "commands": ("confirm", "challenge", "Short commands and formatting"),
    "large": ("confirm", "128000", "Assembled contexts near 128k tokens"),
    "chinese": ("han", "chinese", "Chinese reading"),
    "sampling": ("multirate", "documents", "Long document sampling"),
    "everyday": ("policies", "everyday", "Messages, programming, SQL and reading"),
    "longform": ("policies", "longform", "Long Chinese contexts"),
    "neighbors": ("projection", "field", "One lookup with two neighboring bytes"),
}
NAMES = {
    "bytes4": "Bytes / 4",
    "chars4": "Characters / 4",
    "next_fast": "Fast",
    "blocks": "Blocks",
    "next_balanced": "Balanced",
    "regular": "Regular Tocolo",
    "sampled": "Sampled Tocolo",
}
LABELS = {
    **NAMES,
    "direct2": "Direct 2 KiB",
    "direct4": "Direct 4 KiB",
    "through128": "Blocks to 128 B, then Direct",
    "stride": "Three-byte stride",
    "han_fast": "Han Fast",
    "han_balanced": "Han Balanced",
    "blend": "Blend",
    "sparse": "Sparse corrections",
    "dense": "Dense corrections",
    "policy_fast": "Routed Fast",
    "policy_shared": "Routed Blocks",
    "policy_detailed": "Routed Balanced",
    "selective": "Selective",
    "tokenx": "TokenX",
    "estimate": "TokenEstimate",
    "sample": "TokenEstimate sampled",
    "tocount_default": "ToCount default",
    "tocount_english": "ToCount English",
    "tocount_all": "ToCount all",
    "zlogic": "ZLogic",
    "fast_bytes": "Fast, checked bytes",
    "balanced_bytes": "Balanced, checked bytes",
    "decode_length": "Decode, then characters / 4",
    "decode_fast": "Decode, then Fast",
    "resident_fast": "Fast, resident Wasm",
    "resident_balanced": "Balanced, resident Wasm",
}
BASES = {
    "regular": "regular",
    "sampled": "sampled",
    "bytes": "bytes4",
    "characters": "chars4",
    "fast": "next_fast",
    "balanced": "next_balanced",
    "direct": "direct4",
    "tokenx": "tokenx",
    "tokenestimate": "estimate",
    "tocount": "tocount_default",
    "zlogic": "zlogic",
}
ROUTES = (
    "direct4",
    "through128",
    "selective",
    "policy_fast",
    "policy_shared",
    "policy_detailed",
)
EXTRA = {
    "short": ("direct2", "direct4", "stride", "through128"),
    "chinese": ("han_fast", "han_balanced", "blend"),
    "sampling": ("bal2", "bal4", "bal8", "bal16", "full_fast", "full_balanced"),
    "everyday": ROUTES,
    "longform": ROUTES,
    "neighbors": ("direct4", "low22", "low33", "high22", "low02", "high02"),
}
CALLERS = {"rust": "Rust", "python": "CPython", "node": "Node", "go": "Go"}


def load(test):
    name, group, title = TESTS[test]
    doc = json.loads((DOCS / (name + ".json")).read_bytes())
    runs = doc["timings"][group]
    if not runs or len({row["documents"] for row in runs.values()}) != 1:
        raise ValueError("Expected the same number of texts for each family")
    return title, runs


def client(test, caller, runs):
    if test not in ("complex", "documents"):
        raise ValueError(
            "Client comparisons require --test complex or --test documents"
        )
    group = TESTS[test][1]
    data = json.loads((DOCS / "clients.json").read_bytes())
    name = "kimi" if caller == "go" else "o200k"
    source = data["results"][group]
    native = source["rust_" + name]
    run = runs[name]
    if data["inputs"][group] != run["files"] or any(
        row != run["methods"][k] for k, row in native.items()
    ):
        raise ValueError("The client and native measurements do not match")

    # Match aliases to that language's own length and candidate controls.
    # Go has peer results only here, so its Light controls stay native.
    peer = source["peer_" + caller]
    cases = source.get(caller, peer)
    methods = {
        "bytes4": cases["bytes4"],
        "chars4": cases["units4" if caller == "node" else "chars4"],
        "next_fast": cases.get("fast", native["next_fast"]),
        "next_balanced": cases.get("balanced", native["next_balanced"]),
        "regular": native["regular"],
        "sampled": native["sampled"],
    }
    other = {"chars4", "units4", "bytes4", "fast", "balanced"}
    methods.update({k: v for k, v in {**cases, **peer}.items() if k not in other})
    labels = dict(LABELS)
    if caller == "node":
        labels["chars4"] = "UTF-16 units / 4"
    for k in ("regular", "sampled", "next_fast", "next_balanced"):
        if caller == "go" or k in ("regular", "sampled"):
            labels[k] = "Rust " + labels[k]
    keys = [*NAMES, *(k for k in peer if k not in other)]
    return {name: {"documents": run["documents"], "methods": methods}}, labels, keys


def compare(runs, baseline, keys):
    methods = [v["methods"] for v in runs.values()]
    if any(baseline not in row for row in methods):
        raise ValueError(
            f"{LABELS[baseline]} was not timed on this test for this caller"
        )
    out = {}
    for k in dict.fromkeys(keys):
        if not all(k in row for row in methods):
            continue
        result = {"wape": mean(row[k]["wape"] for row in methods)}
        for key in ("ns", "uJ", "cycles", "instructions", "cores"):
            result[key] = median(row[k][key] for row in methods)
        for key in ("ns", "uJ"):
            result[key + "_ratio"] = median(
                row[k][key] / row[baseline][key] for row in methods
            )
        if all("regular" in row for row in methods):
            result["meets_goal"] = sum(
                row[k]["wape"] <= 5 and 10 * row[k]["ns"] <= row["regular"]["ns"]
                for row in methods
            )
        out[k] = result
    return out


def frontier(scores):
    """Find nondominated measured rows. Equal values do not break ties."""
    metrics = ("wape", "ns", "uJ")

    def dominates(a, b):
        return all(a[k] <= b[k] for k in metrics) and any(a[k] < b[k] for k in metrics)

    return {
        name: row
        for name, row in sorted(scores.items(), key=lambda item: item[1]["ns"])
        if not any(dominates(other, row) for other in scores.values())
    }


def relative_cost(ratio):
    """Keep even small ratios readable without scientific notation."""
    pct = ratio * 100
    if pct >= 1000:
        return f"{pct:,.0f}%"
    if pct >= 1:
        return f"{pct:,.1f}%"
    digits = max(2, 1 - floor(log10(pct))) if pct > 0 else 2
    return f"{pct:.{digits}f}%"


def table(headers, rows):
    widths = [max(map(len, col)) for col in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        print(
            "  ".join(
                s.ljust(w) if j == 0 else s.rjust(w)
                for j, (s, w) in enumerate(zip(row, widths, strict=True))
            )
        )


def show(test, family, reference, all_methods, hardware, caller="rust", pareto=False):
    title, runs = load(test)
    labels = LABELS
    keys = list(NAMES) + list(EXTRA.get(test, ()))
    if caller != "rust":
        runs, labels, keys = client(test, caller, runs)
    if family:
        if family not in runs:
            raise ValueError("Available families for this test are " + ", ".join(runs))
        runs = {family: runs[family]}
    first = next(iter(runs.values()))
    if all_methods:
        keys.extend(first["methods"])
    choice = BASES[reference]
    scores = compare(runs, choice, [*keys, choice])
    if pareto:
        scores = frontier(scores)
    scope = next(iter(runs)) if len(runs) == 1 else f"{len(runs)} families"
    print(f"{title} · {first['documents']:,} texts · {scope} · Apple M5 Max")
    print("Lower error, time and CPU energy are better.")
    print(
        f"Cost is relative to {labels[choice]}. Using 10% of its time means 10× faster.\n"
    )
    headers = [
        CALLERS[caller] + " method",
        "Error",
        "ns/call",
        "µJ/call",
        "Time cost",
        "Energy cost",
    ]
    goals = caller == "rust" and len(runs) > 1 and "regular" in first["methods"]
    if goals:
        headers.append("On target")
    if hardware:
        headers.extend(["CPU cycles", "Instructions", "Cores"])
    rows = []
    for k, v in scores.items():
        values = [
            labels.get(k, k),
            f"{v['wape']:.2f}%",
            f"{v['ns']:,.2f}",
            f"{v['uJ']:,.4f}",
            relative_cost(v["ns_ratio"]),
            relative_cost(v["uJ_ratio"]),
        ]
        if goals:
            values.append(f"{v['meets_goal']}/{len(runs)}")
        if hardware:
            values.extend(
                [
                    f"{v['cycles']:,.0f}",
                    f"{v['instructions']:,.0f}",
                    f"{v['cores']:.2f}",
                ]
            )
        rows.append(values)
    table(headers, rows)
    print("\nError sums the absolute misses and divides by actual tokens.")
    if len(runs) > 1:
        print(
            "Across families, error is the mean. Costs and paired ratios are medians."
        )
    if goals:
        print(
            "On target counts families with ≤5% error and ≥10× speed vs regular Tocolo."
        )
    if pareto:
        print(
            "Pareto view keeps tradeoffs in error, time and energy among selected rows."
        )
        print("Small measured differences can be noise.")
    print(
        "One µJ/call equals one CPU joule per million calls. Estimates can miss individual limits."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test", choices=tuple(TESTS), default="complex")
    cli.add_argument(
        "--caller",
        choices=tuple(CALLERS),
        default="rust",
        help="Client measurements cover complex and documents",
    )
    cli.add_argument("--family", help="Show one family, for example o200k or qwen4")
    cli.add_argument("--relative", choices=tuple(BASES), default="regular")
    cli.add_argument("--all-methods", action="store_true")
    cli.add_argument(
        "--pareto",
        action="store_true",
        help="Show only nondominated measurements in order of time",
    )
    cli.add_argument("--hardware", action="store_true")
    args = cli.parse_args()
    try:
        show(
            args.test,
            args.family,
            args.relative,
            args.all_methods,
            args.hardware,
            args.caller,
            args.pareto,
        )
    except (OSError, ValueError) as error:
        cli.error(str(error))
