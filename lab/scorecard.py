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
    "guard": ("guard", "everyday", "Checks for repeated formatting on everyday inputs"),
    "sentences": ("guard", "sentences", "Chinese sentences"),
    "separators": ("guard", "separators", "Chinese text with inserted runs"),
    "phrases": ("phrases", "everyday", "Short phrase handling on everyday text"),
    "phrase-sentences": ("phrases", "sentences", "Short Chinese sentences"),
    "phrase-separators": ("phrases", "separators", "Chinese text with inserted runs"),
    "commands-zh": ("phrases", "commands_zh", "Short Chinese commands"),
    "commands-ja": ("phrases", "commands_ja", "Japanese control commands"),
    "questions": ("phrases", "questions", "Chinese reading and dialogue questions"),
    "assistance": ("phrases", "assistance", "Chinese conversation turns"),
    "density": ("density", "everyday", "SIMD on everyday text"),
    "density-documents": ("density", "documents", "SIMD on intact documents"),
    "density-long": ("density", "longform", "SIMD on long Chinese contexts"),
    "density-mixed": ("density", "transfer", "SIMD on mixed prompts"),
    "density-technical": ("density", "practical", "SIMD on technical prompts"),
    "kana": ("kana", "everyday", "Character prices on everyday text"),
    "kana-control": ("kana", "commands_ja", "Earlier Japanese commands"),
    "requests-ja": ("kana", "requests_ja", "New Japanese commands"),
    "requests-zh": ("kana", "requests_zh", "New Chinese commands"),
    "dialogs-ja": ("kana", "dialogs_ja", "Japanese conversation turns"),
    "reading-ja": ("kana", "reading_ja", "Japanese questions about earlier passages"),
    "related-ja": ("kana", "related_ja", "Related Japanese sentence pairs"),
    "related-zh": ("kana", "related_zh", "Related Chinese sentence pairs"),
    "lexicon": ("lexicon", "everyday", "Longer phrase checks on everyday text"),
    "hangul": ("hangul", "directives_ko", "Space handling in Korean commands"),
    "hangul-sentences": ("hangul", "related_ko", "Space handling in Korean sentences"),
    "hangul-control": ("hangul", "everyday", "Cost of a Hangul check on everyday text"),
    "lexicon-dialogs": ("lexicon", "dialogs_ja", "Earlier Japanese conversations"),
    "lexicon-separators": ("lexicon", "separators", "Chinese text with inserted runs"),
    "directives-ja": ("lexicon", "directives_ja", "New Japanese directives"),
    "directives-zh": ("lexicon", "directives_zh", "New Chinese directives"),
    "directives-ko": ("lexicon", "directives_ko", "New Korean directives"),
    "related-ko": ("lexicon", "related_ko", "Related Korean sentences"),
    "grid": ("grid", "everyday", "Fixed sample positions on everyday text"),
    "grid-short": (
        "grid",
        "field",
        "Fixed sample positions on code, SQL and translations",
    ),
    "grid-complex": (
        "grid",
        "confirm",
        "Fixed sample positions on math, APIs and emoji",
    ),
    "grid-documents": (
        "grid",
        "documents",
        "Fixed sample positions on intact documents",
    ),
    "grid-long": ("grid", "longform", "Fixed sample positions on long Chinese inputs"),
    "steady": ("steady", "everyday", "Both byte alignments on everyday text"),
    "steady-complex": (
        "steady",
        "confirm",
        "Both byte alignments on math, API text and emoji",
    ),
    "live-small": (
        "steady",
        "live-small",
        "One character added to a base of at most 512 B",
    ),
    "live-medium": (
        "steady",
        "live-medium",
        "One character added to a base of 513 B to 8 KiB",
    ),
    "live-long": ("steady", "live-long", "One character added to a base above 8 KiB"),
    "additional-zh": (
        "lexicon",
        "additional_zh",
        "New questions on earlier Chinese articles",
    ),
    "suffix": ("suffix", "everyday", "Extra bits on everyday inputs"),
    "suffix-long": ("suffix", "longform", "Extra bits on long Chinese inputs"),
    "suffix-pilot": (
        "suffix",
        "field",
        "Extra bits on programming, SQL and translations",
    ),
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
    "coverage_fast": "75% Han coverage, Fast",
    "coverage": "75% Han coverage",
    "adaptive": "Selective with script checks",
    "consensus": "Check for disagreement",
    "veto": "Fall back on periodic bytes",
    "split_fast": "Price runs separately, Fast",
    "split": "Price runs separately",
    "split_fast_cached": "Price runs separately, cached Fast",
    "split_cached": "Price runs separately, cached",
    "selective": "Selective",
    "phrase2": "Two-character discounts",
    "phrase3": "Up to three characters",
    "phrase4": "Up to four characters",
    "phrase128": "Phrases to 128 bytes",
    "phrase512": "Phrases to 512 bytes",
    "uncut": "Phrases without splitting",
    "folded": "Single phrase score",
    "ending": "Indexed phrase score",
    "ending128": "Indexed to 128 bytes",
    "ending512": "Indexed to 512 bytes",
    "brief128": "Selective plus phrases to 128 B",
    "brief512": "Selective plus phrases to 512 B",
    "narrow512": "Fast sample 512 B",
    "narrow1024": "Fast sample 1 KiB",
    "narrow2048": "Fast sample 2 KiB",
    "coarse": "Coarse interior only",
    "scalar512": "Scalar 512 B and 2 KiB",
    "vector512": "SIMD 512 B and 2 KiB",
    "vector512x8": "SIMD 512 B and 4 KiB",
    "vector1024": "SIMD 1 KiB and 4 KiB",
    "vector2048": "SIMD 2 KiB and 4 KiB",
    "paired512": "Paired 512 B and 2 KiB",
    "paired512x8": "Paired 512 B and 4 KiB",
    "paired1024": "Paired 1 KiB and 4 KiB",
    "high512": "One table 512 B and 4 KiB",
    "high1024": "One table 1 KiB and 4 KiB",
    "isolated": "Isolated prices",
    "pairs": "Pair discounts",
    "observed": "Observed phrases",
    "small": "Small dictionary",
    "pure": "Require full coverage",
    "expanded": "Expanded dictionary",
    "compact": "Expanded to 512 B",
    "kana": "Require kana",
    "trained4": "Calibration to four",
    "trained10": "Calibration to ten",
    "index2": "Indexed pairs",
    "index4": "Index to four",
    "unanchored": "No initial price",
    "linear10": "Check every extension",
    "index10": "Index to ten",
    "triples10": "Three-byte characters",
    "brief10": "Index to ten through 512 B",
    "joined10": "Retain leading spaces",
    "mixed10": "Allow mixed scripts",
    "rapid10": "Mixed, three-byte shortcut",
    "local10": "Mixed from calibration",
    "walk": "Reverse trie",
    "walk_local": "Reverse trie from calibration",
    "separated": "Separate repeated runs",
    "shortcut": "Check for possible discounts",
    "short_selective": "Selective with phrases to 512 B",
    "short_fast": "Fast with phrases to 512 B",
    "spaces": "Space or syllable",
    "variable": "Variable step",
    "following": "Read following space",
    "double": "Two syllables per loop",
    "ascii_gaps": "Include ASCII spans",
    "choose_end": "Choose by final byte",
    "grid_fast": "Fixed positions, small budget",
    "grid_four": "Fixed positions, four bytes",
    "grid_full": "Fixed positions, six bytes",
    "grid_half": "Half detailed windows",
    "grid_quarter": "Quarter detailed windows",
    "fade512": "Fade before 512 B",
    "prefix512": "Keep first 512 B",
    "fade4096": "Fade before 4 KiB",
    "prefix4096": "Keep first 4 KiB",
    "fade_quarter": "Fade to quarter detail",
    "full6": "Full scan, one alignment",
    "steady3": "Both alignments, three bytes",
    "raw3": "Drop corrections without refitting",
    "steady4": "Both alignments, four bytes",
    "steady6": "Both alignments, six bytes",
    "preview3": "Cached text, three bytes",
    "preview4": "Cached text, four bytes",
    "preview6": "Cached text, six bytes",
    "slot4": "Cached edit site, four bytes",
    "slot3": "Cached edit site, three bytes",
    "slot6": "Cached edit site, six bytes",
    "build4": "Prepare and edit, four bytes",
    "build3": "Prepare and edit, three bytes",
    "build6": "Prepare and edit, six bytes",
    "low22": "Low 22",
    "low33": "Low 33",
    "high22": "High 22",
    "low02": "Low 02",
    "high02": "High 02",
    "fast_cached": "Routed Fast, cached",
    "fast_grouped": "Routed Fast, grouped",
    "detailed_grouped": "Routed Balanced, grouped",
    "suffix2": "Two extra bits",
    "suffix3": "Three extra bits",
    "suffix4": "Four extra bits",
    "switch3": "Balanced to 128 B, then three bits",
    "switch4": "Balanced to 128 B, then four bits",
    "adjacent2": "Two bits, adjacent",
    "adjacent3": "Three bits, adjacent",
    "adjacent4": "Four bits, adjacent",
    "packed2": "Two bits, packed",
    "packed3": "Three bits, packed",
    "packed4": "Four bits, packed",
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
    "selective": "selective",
    "adaptive": "adaptive",
    "indexed": "ending",
    "brief": "brief512",
    "simd": "vector512",
    "paired": "paired512",
    "high": "high512",
    "narrow": "narrow512",
    "expanded": "expanded",
    "lexicon": "index10",
    "trie": "walk",
    "separated": "separated",
    "grid": "grid_four",
    "hangul": "double",
    "steady": "steady6",
    "edit": "preview6",
    "prefix": "prefix4096",
    "adjacent": "adjacent4",
    "routed": "policy_detailed",
    "direct": "direct4",
    "two": "suffix2",
    "three": "suffix3",
    "four": "suffix4",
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
SUFFIXES = (
    "direct4",
    "suffix2",
    "suffix3",
    "suffix4",
    "adjacent4",
    "switch3",
    "switch4",
)
GUARDS = (
    "policy_fast",
    "policy_detailed",
    "coverage",
    "veto",
    "split_fast",
    "split",
    "selective",
    "adaptive",
)
EXTRA = {
    **{
        name: (
            "selective",
            "separated",
            "spaces",
            "variable",
            "following",
            "double",
            "ascii_gaps",
            "choose_end",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "hangul"
    },
    **{
        name: (
            "selective",
            "grid_four",
            "full6",
            "steady3",
            "steady4",
            "steady6",
            "preview3",
            "preview4",
            "preview6",
            "slot4",
            "slot3",
            "slot6",
            "build4",
            "build3",
            "build6",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "steady"
    },
    **{
        name: (
            "selective",
            "short_selective",
            "separated",
            "grid_fast",
            "grid_four",
            "grid_full",
            "grid_half",
            "grid_quarter",
            "fade512",
            "prefix512",
            "fade4096",
            "prefix4096",
            "fade_quarter",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "grid"
    },
    **{
        name: (
            "direct4",
            "narrow512",
            "narrow1024",
            "scalar512",
            "vector512",
            "paired512",
            "paired512x8",
            "paired1024",
            "high512",
            "vector1024",
            "vector2048",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "density"
    },
    **{
        name: (
            "selective",
            "folded",
            "observed",
            "small",
            "expanded",
            "compact",
            "kana",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "kana"
    },
    **{
        name: (
            "selective",
            "expanded",
            "trained4",
            "trained10",
            "index4",
            "linear10",
            "index10",
            "triples10",
            "brief10",
            "mixed10",
            "rapid10",
            "local10",
            "walk",
            "walk_local",
            "separated",
            "shortcut",
            "short_selective",
            "short_fast",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "lexicon"
    },
    **{
        name: (
            "selective",
            "adaptive",
            "phrase2",
            "phrase3",
            "phrase4",
            "folded",
            "ending",
            "brief512",
        )
        for name, (doc, _, _) in TESTS.items()
        if doc == "phrases"
    },
    "short": ("direct2", "direct4", "stride", "through128"),
    "chinese": ("han_fast", "han_balanced", "blend"),
    "sampling": ("bal2", "bal4", "bal8", "bal16", "full_fast", "full_balanced"),
    "everyday": ROUTES,
    "longform": ROUTES,
    "neighbors": ("direct4", "low22", "low33", "high22", "low02", "high02"),
    "suffix": SUFFIXES,
    "suffix-long": SUFFIXES,
    "suffix-pilot": SUFFIXES,
    "guard": GUARDS,
    "sentences": GUARDS,
    "separators": GUARDS,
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


def proposals_per_base(runs, count):
    """Estimate per-proposal costs from a first edit and repeat edits on the same text."""
    if count < 1:
        raise ValueError("--proposals needs a positive integer")
    out = {}
    share = 1 / count
    for name, row in runs.items():
        measured = row["methods"]
        methods = {
            k: v for k, v in measured.items() if not k.startswith(("slot", "build"))
        }
        for width in (3, 4, 6):
            first = measured[f"build{width}"]
            repeat = measured[f"preview{width}"]
            if first["wape"] != repeat["wape"]:
                raise ValueError("Prepared and repeated edits disagree")
            cost = {
                k: share * first[k] + (1 - share) * repeat[k]
                for k in ("ns", "uJ", "instructions", "cycles")
            }
            # Weight utilization by elapsed time, not by number of calls.
            cost["cores"] = (
                share * first["cores"] * first["ns"]
                + (1 - share) * repeat["cores"] * repeat["ns"]
            ) / cost["ns"]
            methods[f"preview{width}"] = dict(cost, wape=first["wape"])
        out[name] = dict(row, methods=methods)
    return out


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


def show(
    test,
    family,
    reference,
    all_methods,
    hardware,
    caller="rust",
    pareto=False,
    proposals=None,
):
    title, runs = load(test)
    labels = LABELS
    keys = list(NAMES) + list(EXTRA.get(test, ()))
    if caller != "rust":
        runs, labels, keys = client(test, caller, runs)
    if family:
        if family not in runs:
            raise ValueError("Available families for this test are " + ", ".join(runs))
        runs = {family: runs[family]}
    live = test.startswith("live-")
    # A prepared site would dominate a fresh scan even for a single edit.
    # Compare the same amount of setup work when computing the frontier.
    if live and pareto and proposals is None:
        proposals = 1
    if proposals is not None:
        if not live:
            raise ValueError(
                "--proposals requires live-small, live-medium or live-long"
            )
        runs = proposals_per_base(runs, proposals)
        labels = {
            **labels,
            "preview3": "Draft, three bytes",
            "preview4": "Draft, four bytes",
            "preview6": "Draft, six bytes",
        }
    first = next(iter(runs.values()))
    if all_methods:
        keys.extend(first["methods"])
    choice = BASES[reference]
    scores = compare(runs, choice, [*keys, choice])
    if pareto:
        scores = frontier(scores)
    scope = next(iter(runs)) if len(runs) == 1 else f"{len(runs)} families"
    print(f"{title} · {first['documents']:,} texts · {scope} · Apple M5 Max")
    if proposals is not None:
        print(
            f"Proposals per base = {proposals:,}. Each draft includes one initial scan."
        )
        print(
            "Costs per proposal use measured components. Error refers to the resulting total."
        )
    elif live:
        print(
            "Cached rows exclude the initial scan. An edit site also fixes the position."
        )
        print(
            "Prepare and edit includes the scan. Error refers to the resulting total."
        )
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
    for k, v in sorted(scores.items(), key=lambda item: item[1]["ns"]):
        values = [
            labels.get(k, k),
            f"{v['wape']:.2f}%",
            f"{v['ns']:,.2f}",
            f"{v['uJ']:,.4f}",
            relative_cost(v["ns_ratio"]),
            relative_cost(v["uJ_ratio"]),
        ]
        if goals:
            values.append("—" if k == "regular" else f"{v['meets_goal']}/{len(runs)}")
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
        "--proposals",
        type=int,
        help="Average one setup across this many proposals on the same base for live tests. Pareto defaults to one.",
    )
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
            args.proposals,
        )
    except (OSError, ValueError) as error:
        cli.error(str(error))
