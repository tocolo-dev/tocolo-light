"""Create an accuracy comparison from the published TokenX module and installed Light."""

import json
from argparse import ArgumentParser

import numpy as np
from report import LAB, MODES, NAMES, SETS, load, output, table

COUNTERS = ["tokenx", "tiny", "fast", "balanced", "full", "chars4", "length4"]
NICKNAMES = {
    "samples": "TokenX benchmark",
    "holdout": "TokenX holdout",
    "test": "Validation",
    "external": "Multilingual",
    "english": "Dolly English",
    "long": "Long technical",
}


def summarize(label, data):
    truth = np.array([r["y"] for r in data])
    positive = truth > 0
    tokenx = np.abs(np.array([r["tokenx"] for r in data]) - truth)
    result = {}
    for k in COUNTERS:
        count = np.array([r[k] for r in data])
        err = np.abs(count - truth)
        result[k] = {
            "subset": label,
            "method": k,
            "documents": len(truth),
            "positive": int(positive.sum()),
            "wape": float(err.sum() / truth.sum()),
            "mape": float((err[positive] / truth[positive]).mean()),
            "mae_tokens": float(err.mean()),
            "closer_than_tokenx": int((err < tokenx).sum()),
            "equally_close": int((err == tokenx).sum()),
            "farther_than_tokenx": int((err > tokenx).sum()),
            "bias": float((count - truth).sum() / truth.sum()),
        }
    return result


def compare():
    data = json.loads((LAB / "tokenx/predictions.json").read_bytes())
    rows = {}
    sources = {}
    for name in NICKNAMES:
        subset = [r for r in data if r["set"] == name]
        sources[name] = subset
        rows[name] = summarize(name, subset)
        if name not in SETS:
            continue
        texts, meta, y = load(name)
        pred = np.fromfile(LAB / name / "pred.bin", dtype="<u8").reshape(
            len(texts), len(MODES), len(NAMES)
        )
        # Compare the JS package's numbers against independent Rust calls on
        # every evaluation string, across all four modes for o200k.
        if len(texts) != len(subset):
            raise ValueError(f"Missing rows for {name}")
        for i, r in enumerate(subset):
            if r["y"] != y[i, 0] or r["bytes"] != len(texts[i].encode()):
                raise ValueError(f"Different inputs for {name}/{i}")
            if any(r[mode] != pred[i, j, 0] for j, mode in enumerate(MODES)):
                raise ValueError(f"JavaScript and Rust disagree at {name}/{i}")
        for group in sorted(set(meta[:, 1])):
            key = name + "-" + group
            rows[key] = summarize(
                key, [r for i, r in enumerate(subset) if meta[i, 1] == group]
            )
        if name == "english":
            rows["english-request"] = summarize(
                "english-request", [r for r in subset if r["name"] != "response"]
            )
            for lo, hi in [(0, 20), (20, 100), (100, 500), (500, float("inf"))]:
                key = f"english-{lo}"
                rows[key] = summarize(key, [r for r in subset if lo <= r["y"] < hi])
        if name == "external":
            for lang in sorted(set(meta[meta[:, 1] == "passage", 2])):
                key = "xquad-" + lang
                rows[key] = summarize(
                    key, [r for i, r in enumerate(subset) if meta[i, 2] == lang]
                )
    return sources, rows


def markdown(sources, rows):
    def display(key, m="wape"):
        return " | ".join(f"{rows[key][k][m]:.2%}" for k in COUNTERS[:-1])

    def count(key):
        return rows[key]["balanced"]["documents"]

    text = """# TokenX and Tocolo Light

We compared [TokenX 2.2.1](https://github.com/johannschopplich/tokenx/tree/v2.2.1)
with the npm build of Tocolo Light. Both received the same JavaScript strings.
We used TokenX defaults and Light's `o200k` profile. All references are raw-text
`o200k_base` counts. All four Light modes also matched the Rust results on every
validation, multilingual, English and long technical input.

See [processing costs on the same inputs](tocolo.md) for TokenX, all four
Light modes and regular and sampled Tocolo in Node.js.

## Token-weighted error

Lower is better. WAPE sums absolute count errors and divides by the sum of
reference tokens. Characters / 4 rounds up and uses Unicode scalar values.

| Texts | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in NICKNAMES.items():
        text += f"| {label} | {count(key):,} | {display(key)} |\n"
    text += """
The 6,082-text independent benchmark is dominated by translated passages
and questions. In English the gap is smaller. On long technical material,
TokenX has a slight advantage over balanced by total absolute error, while
full has the lowest error here. These results do not rank the libraries on
unmeasured inputs or compare capabilities such as splitting text.

| Independent subset | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in [
        ("external-chat", "MT-Bench turns"),
        ("external-python", "HumanEval prompts"),
    ] + [(k, "XQuAD · " + k.split("-")[1]) for k in rows if k.startswith("xquad-")]:
        text += f"| {label} | {count(key):,} | {display(key)} |\n"
    text += """
## English prompts and responses

We scored [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
after freezing the estimators. A request is the instruction plus its optional
context separated by a blank line. Replies are separate strings. Exact duplicates
were removed. All rows use the same raw-text reference as above.

| Texts | N | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in [
        ("english-request", "All requests"),
        ("english-standalone", "Without context"),
        ("english-context", "With context"),
        ("english-response", "Replies"),
    ]:
        text += f"| {label} | {count(key):,} | {display(key)} |\n"
    text += """
The following table groups prompts and replies by **reference tokens**.
The two error columns give the mean absolute miss in tokens. The final
three columns count which estimator was closer per text. A tie includes
two different estimates equally far from the truth.

| Tokens | N | TokenX MAE | Balanced MAE | TokenX closer | Tied | Balanced closer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in [
        ("english-0", "Under 20"),
        ("english-20", "20–99"),
        ("english-100", "100–499"),
        ("english-500", "500+"),
        ("english", "**All**"),
    ]:
        bal = rows[key]["balanced"]
        tx = rows[key]["tokenx"]
        text += (
            f"| {label} | {count(key):,} | {tx['mae_tokens']:.2f} | {bal['mae_tokens']:.2f} | "
            f"{bal['farther_than_tokenx']:,} | {bal['equally_close']:,} | {bal['closer_than_tokenx']:,} |\n"
        )
    text += """
TokenX has a small edge on English inputs shorter than 20 tokens. Balanced
has lower aggregate error across the entire English set. The [Node
benchmark](benchmarks.md) also measures both libraries on these same strings.

## Mean absolute percentage error

This gives every document with a positive reference count equal weight, matching
the metric in [TokenX's accuracy test](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/accuracy.test.ts).
A token or two on a very short question can be a large percentage.

| Texts | N positive | TokenX | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for key, label in NICKNAMES.items():
        text += f"| {label} | {rows[key]['balanced']['positive']:,} | {display(key, 'mape')} |\n"
    text += """
## TokenX's own inputs

The first nine rows use [the tagged sample definitions](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/fixtures/samples.ts)
and the last three use [their separate holdout](https://github.com/johannschopplich/tokenx/blob/v2.2.1/test/holdout.test.ts).
The source example concatenates the three files without a delimiter. That
tagged source evaluates to 3,560 reference tokens, differing from the 3,496
in the [checked-in chart](https://github.com/johannschopplich/tokenx/blob/v2.2.1/docs/bench.md).
We counted the actual files. Both pinned Tocolo and independent `tiktoken`
returned 3,560. The remaining eight reference counts match the chart.

| Document | Reference | TokenX | Tiny | Fast | Balanced | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for row in sources["samples"] + sources["holdout"]:
        text += (
            f"| {row['name']} | "
            + " | ".join(f"{row[k]:,}" for k in ["y", *COUNTERS[:5]])
            + " |\n"
        )
    text += """
TokenX's 12 inputs were kept out of fitting. Its sample set is useful for
reproducing its benchmark and its three holdouts are too small for a broad
claim. One validation source includes a different excerpt from the same
French work as one of these holdouts. Validation informed development.
We froze scoring before measuring the independent and long sets.

[All metrics and group sizes](tokenx.tsv) include a separate JavaScript
`length4` baseline that counts UTF-16 code units. See also
[CPU measurements](benchmarks.md), [other profiles and tail errors](accuracy.md)
and [reproduction steps](../lab/README.md).
"""
    return text


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sources, rows = compare()
    output("tokenx.md", markdown(sources, rows), args.check)
    output(
        "tokenx.tsv",
        table([v for sub in rows.values() for v in sub.values()]),
        args.check,
    )
