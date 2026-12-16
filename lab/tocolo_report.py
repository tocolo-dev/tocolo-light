"""Publish paired benchmark medians, or check the tables from the tracked snapshot."""

import argparse
import json
import re
from statistics import median

from profiles import BASE, ROOT
from tocolo_cost import MODES, OUT, SIZES, TRIALS

DOCS = ROOT / "docs"
SNAPSHOT = DOCS / "tocolo-cost.json"
REPORT = DOCS / "tocolo.md"
SOURCES = {
    "english": "English",
    "multilingual": "Multilingual",
    "long": "Technical",
    "tokenx-samples": "TokenX samples",
    "tokenx-holdout": "TokenX holdout",
}
LABELS = {
    **{k: f"Light {k.title()}" for k in MODES},
    "regular": "Tocolo regular",
    "sampled": "Tocolo sampled",
    "sampled1024": "Tocolo 16 × 64 B",
    "chars4": "Characters / 4",
    "bytes4": "Bytes / 4",
    "length4": "Length / 4",
    "balanced_details": "Balanced with metadata",
    "tokenx": "TokenX",
    "tiktoken": "tiktoken",
}


def combine(values):
    """Keep all three process medians. Reject any disagreement outside timing."""
    first = values[0]
    if isinstance(first, dict):
        if any(row.keys() != first.keys() for row in values):
            raise ValueError("Different sets of measurements")
        if "wall_ns" in first:
            return {key: [row[key] for row in values] for key in first}
        return {key: combine([row[key] for row in values]) for key in first}
    if not all(v == first for v in values):
        raise ValueError(f"Non-timing data changed between runs: {values}")
    return first


def ratio(a, b):
    x = a / b
    return f"{x:,.{0 if x >= 100 else 1 if x >= 10 else 2}f}×"


def table(header, rows):
    def line(cells):
        return "| " + " | ".join(cells) + " |\n"

    result = line(header) + line(["---"] + ["---:"] * (len(header) - 1))
    for row in rows:
        if len(row) != len(header):
            raise ValueError(row)
        result += line(row)
    return result


def markdown(data):
    if data["tocolo_base"] != BASE or data["trials"] != TRIALS:
        raise ValueError("Mismatched benchmark reference or trial count")
    sets = data["sets"]
    eng = sets["english"]
    blocks = [f"{size}KiB" for size in SIZES]

    def block_label(name):
        return {"1024KiB": "1 MiB", "4096KiB": "4 MiB"}.get(
            name, name.replace("KiB", " KiB")
        )

    def methods(source):
        return sets[source]["methods"]

    def time(key, lang="node", source="english", metric="wall_ns"):
        return median(methods(source)[key][lang][metric])

    def error(key, source="english"):
        return f"{methods(source)[key]['wape']:.2%}"

    def relative(lang, key, base):
        return ratio(time(key, lang), time(base, lang))

    def node_row(k):
        wall = time(k)
        return [
            LABELS[k],
            f"{wall:,.2f}",
            f"{time(k, metric='cpu_ns'):,.2f}",
            relative("node", k, "length4"),
            relative("node", k, "balanced"),
            error(k),
        ]

    text = f"""# Processing cost of Tocolo Light, Tocolo and TokenX

For {eng["texts"]:,} distinct [English prompts and replies](tokenx.md#english-prompts-and-responses),
**TokenX took {relative("node", "tokenx", "balanced")} the time of Light Balanced** in Node.js.
Regular Tocolo took {relative("node", "regular", "balanced")} and its default sampled API took
{relative("node", "sampled", "balanced")} the time of Balanced. Token-weighted error was
{error("balanced")} for Balanced, {error("tokenx")} for TokenX and {error("length4")} for the length rule.

See [the other estimators](peers.md) for Go, ToCount’s direct formula
and the comparison with ZLogic before and after calibration.

## Same JavaScript strings

Warm nanoseconds per text in Node {data["node"]}. Smaller is better. Multipliers
divide the row's elapsed time by the named baseline. CPU time sums all threads.
Each timing is the median of three process medians. Each process timed 11
batches and divided each batch time by its number of texts.

"""
    text += table(
        ["Method", "Elapsed ns", "CPU ns", "vs length / 4", "vs Balanced", "Error"],
        [node_row(k) for k in ("length4", *MODES, "regular", "sampled", "tokenx")],
    )
    cold = {k: median(v) for k, v in data["startup_ms"].items()}
    lengths = methods("english")["length4"]["node"]["wall_ns"]
    text += f"""
The length rule rounds `text.length / 4` up. Its {min(lengths):.2f}–{max(lengths):.2f} ns process
medians include the JavaScript loop and call. Ratios against this very small
denominator vary with the runtime. TokenX cost {relative("node", "tokenx", "regular")} as much as
regular Tocolo and {relative("node", "tokenx", "sampled")} as much as its sampled API here.

**Every default sampled call in this English set performed a full count.**
Tocolo {data["tocolo"]} needs a budget larger than 32 windows of 1,024 bytes.
With its 25% cap, it counts the entire input through 131,075 UTF-8 bytes.
We checked both sides of that boundary. Longer texts can also fall back.
The sampled API returns extra information, including a nominal 95% interval.
Regular `gpt-4o` text counting uses the exact local `o200k_base` tokenizer.

**First use in Node.** Import, initialization and one `hello world` count
took {cold["tokenx"]:.2f} ms for TokenX, {cold["balanced"]:.2f} ms for Light Balanced,
{cold["regular"]:.2f} ms for regular Tocolo and {cold["sampled"]:.2f} ms for its sampled API.
These medians cover 11 fresh processes per method, excluding Node startup.
The OS file cache can stay warm. This cost matters for short-lived programs.

## How content changes the comparison

Elapsed microseconds per call in Node. The ratio is TokenX time divided by
Balanced time. Errors divide the sum of absolute misses by the total reference
tokens (WAPE). They describe the set as a whole. See [individual text errors
and sources](tokenx.md).

"""
    keys = ["balanced", "full", "regular", "sampled", "tokenx"]
    text += table(
        [
            "Inputs",
            "Texts",
            "Balanced",
            "Full",
            "Regular",
            "Sampled",
            "TokenX",
            "Ratio",
        ],
        [
            [
                label,
                f"{sets[name]['texts']:,}",
                *[f"{time(k, 'node', name) / 1000:,.3f}" for k in keys],
                ratio(time("tokenx", "node", name), time("balanced", "node", name)),
            ]
            for name, label in SOURCES.items()
        ],
    )
    text += "\n" + table(
        ["Inputs", "Length / 4", "Balanced", "Full", "TokenX", "Regular", "Sampled"],
        [
            [
                label,
                *[
                    error(k, name)
                    for k in (
                        "length4",
                        "balanced",
                        "full",
                        "tokenx",
                        "regular",
                        "sampled",
                    )
                ],
            ]
            for name, label in SOURCES.items()
        ],
    )
    text += """
TokenX had slightly lower error than Balanced on technical documents.
Full scored all the text and had lower error than both on that set. TokenX
led all Light modes on its nine examples. The multilingual set is dominated
by translated passages and questions. These rankings depend on the mix.

## Python and Rust on the English set

Warm nanoseconds per text. Python uses the inline `(len(text) + 3) // 4`.
Rust's `str::len()` gives a stored UTF-8 byte length. Counting Unicode scalar
values via `chars().count()` requires a scan. Each multiplier below uses
the **character** rule in its own language. TokenX runs in JavaScript.

"""

    def other_row(k):
        row = [LABELS[k]]
        for lang in ("python", "rust"):
            if lang in methods("english")[k]:
                row.extend([f"{time(k, lang):,.2f}", relative(lang, k, "chars4")])
            else:
                row.extend(["—", "—"])
        return row

    text += table(
        ["Method", "Python ns", "vs chars / 4", "Rust ns", "vs chars / 4"],
        [
            other_row(k)
            for k in (
                "bytes4",
                "chars4",
                *MODES,
                "balanced_details",
                "regular",
                "sampled",
                "tiktoken",
            )
        ],
    )
    text += f"""
On this workload regular Tocolo used {relative("python", "regular", "balanced")} Balanced's time
in Python and {relative("rust", "regular", "balanced")} in Rust. Sampling took
{relative("python", "sampled", "regular")} the regular time in Python and
{relative("rust", "sampled", "regular")} in Rust. The Python wheel accelerates
`text_tokens`. Its `estimate_sampled` path encodes UTF-8, passes options over
the C interface and decodes JSON. Native Rust avoids this binding overhead.
Light's `tokens` returns an integer. Its metadata row uses `estimate`. The
tiktoken comparison also constructs token IDs.

## When Tocolo actually samples

The size sweep joins the English strings with blank lines. Each size uses
nonoverlapping whole blocks, trimming incomplete UTF-8 characters at the
edges and dropping the final partial block. Different sizes reuse the same
source text. The largest two sizes have few examples and are illustrative.

"""
    text += table(
        [
            "Size",
            "Texts",
            "Full fallbacks",
            "Payload¹",
            "Sampled error",
            "16 × 64 B error",
            "Balanced error",
            "Full error",
            "TokenX error",
        ],
        [
            [
                block_label(name),
                str(sets[name]["texts"]),
                str(methods(name)["sampled"]["fallbacks"]),
                f"{methods(name)['sampled']['scored_bytes'] / sets[name]['bytes']:.2%}",
                *[
                    error(k, name)
                    for k in ("sampled", "sampled1024", "balanced", "full", "tokenx")
                ],
            ]
            for name in blocks
        ],
    )
    text += """
¹ Payload is the share of input bytes inside Tocolo's default windows,
including full counts on fallback. The default adaptive sampler targets a
1% relative interval half-width. Actual errors may exceed the target.
The **16 × 64 B** variant fixes both strata limits at 16 and uses 64-byte
windows. That matches Balanced's nominal 1,024-byte budget. The two methods
select different windows and read extra context beyond their payloads.

Elapsed **microseconds** per document, including each binding's work. Compare
within a runtime. Native Rust here is single-threaded. Tocolo's installed
packages can use multiple cores.

"""

    def block_row(name, lang, label):
        def value(k):
            return (
                f"{time(k, lang, name) / 1000:,.3f}"
                if lang in methods(name)[k]
                else "—"
            )

        return [
            f"{label} · {block_label(name)}",
            *map(
                value,
                ("balanced", "full", "regular", "sampled", "sampled1024", "tokenx"),
            ),
        ]

    text += table(
        ["Input", "Balanced", "Full", "Regular", "Sampled", "16 × 64 B", "TokenX"],
        [
            block_row(name, lang, label)
            for lang, label in (
                ("node", "Node"),
                ("python", "Python"),
                ("rust", "Rust"),
            )
            for name in blocks
        ],
    )
    text += """
At **1 MiB**, elapsed time and CPU consumption can diverge. These values
are milliseconds per text. CPU includes parallel workers and runtime work.

"""

    def cpu_row(k):
        return [
            LABELS[k],
            *[
                f"{time(k, lang, '1024KiB', metric) / 1e6:,.4f}"
                if lang in methods("1024KiB")[k]
                else "—"
                for lang in ("node", "python")
                for metric in ("wall_ns", "cpu_ns")
            ],
        ]

    text += table(
        ["Method", "Node elapsed", "Node CPU", "Python elapsed", "Python CPU"],
        [
            cpu_row(k)
            for k in ("balanced", "regular", "sampled", "sampled1024", "tokenx")
        ],
    )
    text += """
Light Balanced scores at most 1,024 payload bytes in a borrowed UTF-8 string.
The Python accelerator reused warm UTF-8 views. A first conversion can cost
linear time. The Node package validates the entire JS string, encodes
it into WebAssembly memory and clears that memory on return.
TokenX splits the complete string and applies rules to its segments.
See [the scoring method](method.md#work-budgets).

## Estimates built into regular Tocolo

A model can also use a proxy or reconstruction for **every** text. This is
independent of window sampling. The table times the usual integer API for
the same English inputs and the indicated model. The ratios divide Tocolo
time by the corresponding Light Balanced time. Times are nanoseconds.

"""

    def profile_row(key, profile):
        label = profile["model"] + (" (no asset)" if key == "qwen3-proxy" else "")
        row = [label, profile["quality"]]
        for lang in ("node", "python"):
            a, b = [median(profile[lang][k]["wall_ns"]) for k in ("tocolo", "balanced")]
            row.extend([f"{a:,.0f}", f"{b:,.0f}", ratio(a, b)])
        return row

    text += table(
        [
            "Model",
            "Tocolo quality",
            "Node Tocolo",
            "Node Light",
            "Ratio",
            "Python Tocolo",
            "Python Light",
            "Ratio",
        ],
        [profile_row(k, p) for k, p in data["profiles"].items()],
    )
    q = data["profiles"]["qwen3-proxy"]
    text += f"""
Without its tokenizer asset, Tocolo used the `o200k_base` proxy for Qwen3.
Against the local Qwen3 tokenizer the proxy had {q["tocolo_difference"]:.2%} error and
Light had {q["light_difference"]:.2%}. The other estimated families have no independent
provider counts here. Agreement with their local approximations cannot
establish hosted accuracy.

## Reproducibility

- {data["platform"]}, Node {data["node"]}, Koffi {data["koffi"]}, CPython {data["python"]},
  tiktoken {data["tiktoken"]} and {data["rust"]}.
- Light {data["light"]}, Tocolo {data["tocolo"]} (`{BASE[:12]}`) and
  [TokenX {data["tokenx"]}](https://github.com/johannschopplich/tokenx/tree/v{data["tokenx"]}).
  Node used the packed Light Wasm and Tocolo native packages and the published
  TokenX `estimateTokenCount` with default options. Python used the accelerated
  wheels. Rust compiled both libraries into one release binary.
- Each warm batch visits every text in order. Calibration doubles complete passes
  until at least 3 ms, then warms up again. Method order rotates between
  batches. Warm timing excludes setup, model loading, disk access and verification.
  Ratios use the snapshot values before table rounding. These are
  throughput measurements on one host. [Fixed-length measurements](benchmarks.md)
  come from separate runs.
- We compared every raw-text reference with tiktoken `encode_ordinary`,
  checked integer counts and sampling decisions across all three bindings
  and matched TokenX against the earlier [accuracy evaluation](tokenx.md)
  on the five shared sets. No timing inputs were used to fit the scorer.
- [Reproduction steps](../lab/README.md#paired-cost-comparison) and
  [aggregate results](tocolo-cost.json). Warm timing arrays contain the three
  process results in run order. P90 refers to batch averages within a
  process. The corpus, packages and per-text results stay local.
"""
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        data = json.loads(SNAPSHOT.read_bytes())
        if REPORT.read_text() != markdown(data):
            raise SystemExit("Timing report is out of sync with its snapshot")
        print("Paired timing report matches the snapshot")
    else:
        data = combine(
            [json.loads((OUT / f"pass-{i}.json").read_bytes()) for i in (1, 2, 3)]
        )
        data["startup_ms"] = json.loads((OUT / "startup.json").read_bytes())
        text = markdown(data)
        # Keep each triplet of aggregate timings on a single line in code review.
        snapshot = re.sub(
            r"\[\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)\s+\]",
            r"[\1, \2, \3]",
            json.dumps(data, indent=2),
        )
        SNAPSHOT.write_text(snapshot + "\n")
        REPORT.write_text(text)


if __name__ == "__main__":
    main()
