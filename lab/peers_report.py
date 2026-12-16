"""Regenerate the peer tables from local runs. --check only needs the tracked summary."""

import argparse
import json
import platform
import re
from statistics import median

from peers import OUT, SOURCES, TARGETS, check, summaries
from profiles import ROOT
from tocolo_cost import LAB, MODES
from tocolo_report import LABELS, ratio, table

DOCS = ROOT / "docs"
SNAPSHOT = DOCS / "peers.json"
REPORT = DOCS / "peers.md"
NAMES = {
    **LABELS,
    "stock": "ZLogic built-in",
    "fit": "ZLogic mixed fit",
    "english": "ToCount English",
    "all": "ToCount all languages",
    "direct": "ToCount English direct",
    "universal": "ToCount universal",
    "estimate": "TokenEstimate",
    "sample": "TokenEstimate sampled",
}
PEERS = {
    "go": ("bytes4", "chars4", *MODES, "estimate", "sample", "stock", "fit"),
    "python": (
        "chars4",
        *MODES,
        "direct",
        "english",
        "all",
        "universal",
        "stock",
        "fit",
    ),
    "node": ("length4", *MODES, "regular", "sampled", "tokenx", "stock", "fit"),
    "rust": ("bytes4", "chars4", *MODES, "stock", "fit"),
}


def by_language():
    """Split the translation benchmark into paired Kimi K2 comparisons by language."""
    path = LAB / "external/groups.json"
    check(
        path,
        json.loads((DOCS / "datasets.json").read_bytes())["corpora"]["external"][
            "groups"
        ],
    )
    groups = json.loads(path.read_bytes())
    with (OUT / "go-1.jsonl").open() as f:
        raw = dict(zip(SOURCES, map(json.loads, f), strict=True))["multilingual"][
            "counts"
        ]
    labels = json.loads((OUT / "multilingual-kimi.json").read_bytes())["reference"]
    out = {}
    for lang in sorted({g[2] for g in groups if g[1] == "passage"}):
        ids = [
            i
            for i, g in enumerate(groups)
            if g[1] in ("passage", "question") and g[2] == lang
        ]

        def pick(values, indices=ids):
            return [values[i] for i in indices]

        y, b = pick(labels), pick(raw["balanced"])
        out[lang] = {"texts": len(ids), "tokens": sum(y)}
        for key in ["balanced", "full", "estimate", "sample"]:
            row = summaries(pick(raw[key]), y, b)
            out[lang][key] = {"wape": row["wape"], "bias": row["bias"]}
    return out


def collect():
    data = json.loads((OUT / "scores.json").read_bytes())
    data.update(
        platform=platform.platform(),
        xquad=by_language(),
        cjk=json.loads((OUT / "cjk.json").read_bytes()),
        benchmarks={},
    )
    for lang, keys in PEERS.items():
        passes = [
            json.loads((OUT / f"{lang}-{i}.json").read_bytes()) for i in (1, 2, 3)
        ]
        if len({p["version"] for p in passes}) != 1:
            raise ValueError(f"{lang} version changed during timing")
        bench = data["benchmarks"][lang] = {"version": passes[0]["version"], "sets": {}}
        for source in SOURCES:
            base = data["sets"][source]["targets"]["o200k"]
            rows = bench["sets"][source] = {}
            for key in keys:
                results = [p["sets"][source][key] for p in passes]
                estimates = [
                    (r if lang != "python" else base[key])["wape"] for r in results
                ]
                if len(set(estimates)) != 1:
                    raise ValueError(f"Inconsistent counts for {lang} {source} {key}")
                rows[key] = {
                    "wape": estimates[0],
                    "wall_ns": [r["wall_ns"] for r in results],
                }
                if (lang == "go" and key in ("sample", "estimate")) or (
                    lang == "node" and key == "tokenx"
                ):
                    rows[key].update(
                        {
                            k: results[0][k]
                            for k in ("bias", "mae", "zero", "closer", "ties")
                        }
                    )
    return data


def markdown(data):
    sources = data["sets"]
    benches = data["benchmarks"]

    def numbers(lang, source, key):
        return benches[lang]["sets"][source][key]

    def ns(lang, key, source="english"):
        return median(numbers(lang, source, key)["wall_ns"])

    def cost(lang, key, base, source="english"):
        return ratio(ns(lang, key, source), ns(lang, base, source))

    def benchmark(lang):
        base = "length4" if lang == "node" else "chars4"
        rows = []
        for key in PEERS[lang]:
            label = (
                "ZLogic generic prior"
                if lang == "go" and key == "stock"
                else NAMES[key]
            )
            rows.append(
                [
                    label,
                    f"{ns(lang, key):,.2f}",
                    cost(lang, key, base),
                    cost(lang, key, "balanced"),
                    *[f"{numbers(lang, s, key)['wape']:.2%}" for s in SOURCES],
                ]
            )
        return table(
            [
                "Method",
                "English ns",
                "vs / 4",
                "vs Balanced",
                "English error",
                "Multilingual error",
                "Technical error",
            ],
            rows,
        )

    text = f"""# How Light compares with other token estimators

On the English set, Light Balanced had lower token-weighted error than
TokenEstimate, ToCount, TokenX and ZLogic on their respective targets.
Balanced took {cost("go", "balanced", "estimate")} the time of TokenEstimate
in Go and {cost("node", "balanced", "stock")} the time of ZLogic’s built-in model in Node.js.
ToCount’s direct English formula took {cost("python", "direct", "balanced")} the time of Balanced
in Python. TokenEstimate was more accurate on Chinese text with Kimi K2.

Compare times within each language. The tests run each implementation in the
same process on the same strings. Each timing table gives warm elapsed
nanoseconds per English text, plus ratios against the character rule and
Balanced. The final three columns report weighted absolute percentage error
(WAPE). Lower is better for both time and error.

[Inputs](tokenx.md) include {sources["english"]["texts"]:,} English prompts and replies,
{sources["multilingual"]["texts"]:,} mostly multilingual texts and {sources["long"]["texts"]:,} technical documents.
References count raw text without framing. We sum absolute count differences
and divide by the total reference tokens. A lower WAPE does not imply that
a method wins on every example or has a guaranteed error bound.

## Which estimate was closer on each English text?

Each row pairs the same input with its tokenizer reference. Ties mean the
two absolute errors were equal. The last two columns are mean absolute
misses in tokens, so errors on longer texts can matter more.

"""
    comparisons = []
    for label, profile, result in [
        ("TokenEstimate", "kimi", numbers("go", "english", "estimate")),
        ("ToCount English", "o200k", sources["english"]["targets"]["o200k"]["english"]),
        (
            "ZLogic built-in (Python)",
            "o200k",
            sources["english"]["targets"]["o200k"]["stock"],
        ),
        ("TokenX", "o200k", numbers("node", "english", "tokenx")),
    ]:
        light = sources["english"]["targets"][profile]["balanced"]
        wins = sources["english"]["texts"] - result["closer"] - result["ties"]
        comparisons.append(
            [
                label,
                "Kimi K2" if profile == "kimi" else "o200k_base",
                f"{wins:,}",
                f"{result['ties']:,}",
                f"{result['closer']:,}",
                f"{light['mae']:.2f}",
                f"{result['mae']:.2f}",
            ]
        )
    text += table(
        [
            "Peer",
            "Reference",
            "Balanced closer",
            "Ties",
            "Peer closer",
            "Balanced MAE",
            "Peer MAE",
        ],
        comparisons,
    )
    text += """
## Go · Kimi K2

[TokenEstimate v0.1.0](https://github.com/infinigence/tokenestimate/tree/v0.1.0)
ships a Kimi K2 preset. We used its default and the documented
`WithSampling(1000, 500)` variant. Light uses its `kimi` profile. We loaded
the original [Kimi K2 vocabulary and split pattern](https://huggingface.co/moonshotai/Kimi-K2-Instruct/tree/fd1984e2b7a3350dbf7305fe73a4ede25c14de50)
in tiktoken and verified that all 36,098 ordinary-text counts agree with the
saved local Kimi labels. ZLogic has no Kimi baseline in this release.

"""
    text += benchmark("go")
    zh = data["xquad"]["zh"]
    wins = sum(
        x["balanced"]["wape"] < x["estimate"]["wape"] for x in data["xquad"].values()
    )
    text += f"""
Go's character rule counts runes. Its byte rule reads a stored length.
Light includes cgo and whole-string UTF-8 validation. TokenEstimate is pure
Go. Sampling still needs the rune count. On the technical set the sampled
variant took {cost("go", "sample", "estimate", "long")} as long as the default.

**Chinese is an exception.** Balanced had lower error than TokenEstimate
in {wins} of 12 XQuAD languages. On {zh["texts"]} Chinese inputs, Light's signed bias
was {zh["balanced"]["bias"]:+.2%} relative to the reference. Full made little difference.
The issue persists when Light scores the entire text.

"""
    text += table(
        ["XQuAD", "Texts", "Balanced", "Full", "TokenEstimate", "Sampled"],
        [
            [
                k,
                str(row["texts"]),
                *[
                    f"{row[x]['wape']:.2%}"
                    for x in ["balanced", "full", "estimate", "sample"]
                ],
            ]
            for k, row in data["xquad"].items()
        ],
    )
    text += """
### Three additional Kimi checks

After seeing the Chinese result we tested the three East Asian articles
in [TokenX’s fixtures](https://github.com/johannschopplich/tokenx/tree/v2.2.1/test/fixtures/texts).
Each article contributes a single whole-document result and a separate
paragraph result. The latter scores nonempty trimmed blocks split at blank
lines. These are correlated pieces of one article per language. Each row
uses Kimi K2 as the reference and the Go implementations.

"""
    examples = []
    for key, label in [
        ("cat-ja", "Japanese"),
        ("cat-ko", "Korean"),
        ("cat-zh", "Chinese"),
    ]:
        item = data["cjk"][key]
        for i, part in enumerate(["whole", f"{item['paragraphs']} paragraphs"]):
            examples.append(
                [
                    f"{label} · {part}",
                    *[
                        f"{item[k][i]:.2%}"
                        for k in ("balanced", "full", "estimate", "sample", "fit")
                    ],
                ]
            )
    text += table(
        ["Article", "Balanced", "Full", "TokenEstimate", "Sampled", "ZLogic mixed fit"],
        examples,
    )
    text += """
## Python · o200k_base

[ToCount 0.5](https://github.com/openscilab/tocount/tree/v0.5) exposes both
a universal ruleset and tokenizer-specific linear formulas. O200K English
direct calls `linear_tokens_estimator_english` from the O200K submodule.
English and all languages call `estimate_text_tokens` with the selected
enum bound in advance. The direct and public English calls returned identical
counts on all inputs. The published wheel omitted imported subpackages, so
we ran the unmodified tagged source.

"""
    text += benchmark("python")
    text += f"""
The linear estimates read Python's stored character count, apply a slope
and intercept, then round. That makes them particularly cheap on long texts.
On the technical set the direct English function took {ns("python", "direct", "long"):.0f} ns versus
{ns("python", "balanced", "long"):.0f} ns for Balanced. Light's wheel uses its native accelerator.
ZLogic and ToCount run Python code. The inline baseline uses `(len(text)+3)//4`.

## Node.js · o200k_base

This run adds ZLogic to the [Tocolo and TokenX experiment](tocolo.md).
The JavaScript rule uses UTF-16 code units. Both Tocolo APIs return the
full local count on these texts. The linked experiment covers larger
documents where sampling actually starts, CPU time and first use.

"""
    text += benchmark("node")
    text += """
## Rust · o200k_base

Both counters borrow valid UTF-8. The relative cost column uses a Unicode
scalar scan. The byte rule reads the known length. Light and ZLogic both
run compiled Rust code with the same release settings.

"""
    text += benchmark("rust")
    text += """
## How calibration affects the result

[ZLogic token-calibrator 1.0.1](https://github.com/zlogic-labs/token-calibrator/tree/ef0e5485c27ec050e6b6f0111d44ddd74df1bed7)
can use shipped model rates or update them from labeled examples. We used
the Python trainer with its default settings, then loaded the same matrices
into each port's reusable `TokenEstimator`. Observation and setup time are
excluded. The mixed fit sees all 33,030 Light fitting examples, including
random strings, repeated characters and synthetic edge cases.

After seeing the mixed results we tested how much **training mix** matters.
This exploratory check gives ZLogic advance knowledge of the broad workload.
Each domain fit sees only the specified subset of the original fitting set.
All four models use the same partition. No development or evaluation texts
were used to train any method in these experiments. The overlap check covers
our fitting data. We cannot rule out overlap in third-party pretraining.

"""
    pools = [
        "Prose, brief and writing",
        "Translated, messages and language",
        "Rust and technical",
    ]
    text += table(
        ["Evaluation", "Fit categories", "Fit texts"],
        [
            [label, pool, f"{sources[s]['domain_fit']:,}"]
            for (s, label), pool in zip(
                [
                    ("english", "English"),
                    ("multilingual", "Multilingual"),
                    ("long", "Technical"),
                ],
                pools,
                strict=True,
            )
        ],
    )
    text += """
The table uses the Python estimates so each comparison uses one rounding
convention. Stock means a shipped baseline for GPT-4o, GPT-4 and Llama
3.1 8B, and the generic prior for Kimi. ToCount has no Kimi-specific option.
The two ToCount columns use the corresponding tokenizer profiles. Both
ZLogic fits use exact raw-text labels supplied locally, without API calls.

"""
    rows = []
    for profile, (model, _) in TARGETS.items():
        for source, group in sources.items():
            results = group["targets"][profile]
            rows.append(
                [
                    model
                    + " · "
                    + {
                        "english": "English",
                        "multilingual": "Multilingual",
                        "long": "Technical",
                    }[source],
                    *[
                        f"{results[key]['wape']:.2%}" if key in results else "—"
                        for key in [
                            "balanced",
                            "stock",
                            "fit",
                            "domain",
                            "english",
                            "all",
                        ]
                    ],
                ]
            )
    text += table(
        [
            "Target and set",
            "Balanced",
            "Stock",
            "Mixed fit",
            "Domain fit",
            "ToCount English",
            "ToCount all",
        ],
        rows,
    )
    text += f"""
Training on closer material helped the GPT-4o English result relative to
the full mixed fit, but the built-in rates still had the lowest error of
the three ZLogic options there. The mixed fit helped on technical material.
A different stream of observations can yield different results.

## Reproducibility

- {data["platform"]}, CPython {benches["python"]["version"]}, tiktoken {data["tiktoken"]},
  Node {benches["node"]["version"]}, {benches["go"]["version"]}, {benches["rust"]["version"]}.
  We compiled ZLogic's TypeScript with TypeScript 5.9.3 using the project's build settings.
- Three processes per language. Each process warmed the counters, calibrated
  whole-set passes to at least 3 ms, then rotated the methods through 11
  timed batches. Each value is the median of three process medians. Ratios
  use those medians before rounding for display. The length rule includes
  loop overhead. Values near the timing floor vary between runs.
- The two Node tables in this repository come from independent runs with
  different sets of methods. Avoid mixing times across experiments. The
  Python, Go, Rust and Node bindings have different conversion and dispatch
  costs. Each language table uses that implementation's actual predictions.
  We required exact agreement across Light ports. For ZLogic, Python rounds
  ties to even and the other ports can differ by one token.
- [Measurement commands](../lab/README.md#other-estimators) and
  [aggregate measurements](peers.json) include both the methodology and
  per-workload times. Only summaries ship with the repository.
"""
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if REPORT.read_text() != markdown(json.loads(SNAPSHOT.read_bytes())):
            raise SystemExit("Peer report does not match the measurements")
        print("Peer report matches the measurements")
    else:
        data = collect()
        report = markdown(data)
        snapshot = re.sub(
            r"\[\s+([\d.]+),\s+([\d.]+),\s+([\d.]+)\s+\]",
            r"[\1, \2, \3]",
            json.dumps(data, indent=2),
        )
        SNAPSHOT.write_text(snapshot + "\n")
        REPORT.write_text(report)
