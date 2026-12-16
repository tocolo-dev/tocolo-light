"""Measure the compiled production path over every corpus, mode and family."""

import argparse
import csv
import io
import json
import subprocess
from hashlib import sha256

import numpy as np
from profiles import BASE, PROFILES, ROOT

LAB = ROOT / "target/lab"
OUTPUT = ROOT / "docs"
MODES = ["balanced", "fast", "full", "tiny"]
ORDER = ["tiny", "fast", "balanced", "full", "chars4"]
NAMES = [r[0] for r in PROFILES]
EXACT = [i for i, p in enumerate(PROFILES) if p[2] == "exact"]
PROXY = [i for i, p in enumerate(PROFILES) if p[2] == "estimate"]
SETS = ["external", "long", "english", "test"]
DIGESTS = {
    "english": "1088447666d17ca90b4cc2ab0fba2312964cb19fd1ea5567823d8005b0540db9",
    "train": "3ff59b727edc902c3cf37b98dd968618cee234578ac70b3e760c524132dbfc4a",
    "test": "7af0bd32f8277ae9a3679490380ba01efd8256c43e23180025b08b63f682ffce",
    "external": "18bbeeb1e4ced67d6178ef7291d074b181f0421c484d0e3be0a2c0b8fa32e540",
    "long": "dc3336b4170633b02d29f61ccc9564e83be3cd65e3fcbb3885382d9485adbc4d",
}


def output(name, content, check=False):
    path = OUTPUT / name
    if check:
        if not path.is_file() or path.read_text() != content:
            raise ValueError(f"Stale report: {path}")
    else:
        path.write_text(content)
        print("Wrote", path.relative_to(ROOT))


def load(name):
    path = LAB / name
    raw = (path / "texts.jsonl").read_bytes()
    if sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError(
            f"Unrecognized corpus {name}. Review and version the changed data."
        )
    texts = [json.loads(line) for line in raw.splitlines()]
    meta = np.array(json.loads((path / "groups.json").read_bytes()), dtype=object)
    y = np.loadtxt(path / "labels.tsv", dtype=np.int64)
    if len(meta) != len(texts) or y.shape != (len(texts), len(PROFILES)):
        raise ValueError("Inconsistent label or metadata shape")
    methods = (path / "methods.tsv").read_text().splitlines()
    if [(p.split("\t")[0], p.split("\t")[1]) for p in methods] != [
        (m, q) for _, m, q in PROFILES
    ]:
        raise ValueError("Reference order or quality changed")
    if (LAB / "train/methods.tsv").read_bytes() != (path / "methods.tsv").read_bytes():
        raise ValueError("Reference method changed")
    return texts, meta, y


def evaluate(name, texts):
    folder = LAB / name
    with (folder / "texts.bin").open("rb") as reader:
        for text in texts:
            raw = text.encode()
            size = int.from_bytes(reader.read(4), "little")
            if size != len(raw) or reader.read(size) != raw:
                raise ValueError("Binary feature input differs from labeled text")
        if reader.read(1):
            raise ValueError("Extra binary feature input")
        reader.seek(0)
        with (folder / "pred.bin").open("wb") as out:
            subprocess.run(
                [
                    "cargo",
                    "run",
                    "--locked",
                    "--release",
                    "--offline",
                    "--quiet",
                    "-p",
                    "tocolo-light-lab",
                ],
                cwd=ROOT,
                stdin=reader,
                stdout=out,
                check=True,
            )
    a = np.fromfile(folder / "pred.bin", dtype="<u8").reshape(
        len(texts), len(MODES), len(NAMES)
    )
    predictions = {k: a[:, i, :].astype(np.int64) for i, k in enumerate(MODES)}
    for method, counts in [
        ("chars4", [len(s) for s in texts]),
        ("bytes4", [len(s.encode()) for s in texts]),
    ]:
        predictions[method] = np.broadcast_to(
            (np.array(counts)[:, None] + 3) // 4, (len(texts), len(NAMES))
        )
    return predictions


def metrics(y, p):
    err = p - y
    ab = np.abs(err)
    big = y >= 20
    small = ~big
    ratios = ab[big] / y[big]
    return {
        "comparisons": y.size,
        "reference_tokens": int(y.sum()),
        "absolute_error": int(ab.sum()),
        "wape": float(ab.sum() / y.sum()),
        "bias": float(err.sum() / y.sum()),
        "ge20": int(big.sum()),
        "p50_ge20": float(np.median(ratios)) if big.any() else None,
        "p90_ge20": float(np.quantile(ratios, 0.90)) if big.any() else None,
        "p99_ge20": float(np.quantile(ratios, 0.99)) if big.any() else None,
        "over20pct_ge20": float(np.mean(ratios > 0.20)) if big.any() else None,
        "short_mae": float(ab[small].mean()) if small.any() else None,
    }


def score_set(name, texts, meta, y, estimates):
    rows = []

    def summarize(label, group, family, ids):
        truth = y[group][:, ids]
        for mode, p in estimates.items():
            rows.append(
                dict(
                    dataset=name,
                    subset=label,
                    family=family,
                    mode=mode,
                    documents=int(group.sum()),
                    **metrics(truth, p[group][:, ids]),
                )
            )

    all_docs = np.ones(len(texts), dtype=bool)
    summarize("all", all_docs, "exact", EXACT)
    summarize("all", all_docs, "reconstructed", PROXY)
    for i, family in enumerate(NAMES):
        summarize("all", all_docs, family, [i])
    for group in sorted(set(meta[:, 1])):
        summarize(group, meta[:, 1] == group, "exact", EXACT)
    if name == "english":
        summarize("request", meta[:, 1] != "response", "exact", EXACT)
    if name == "external":
        languages = sorted(set(meta[meta[:, 1] == "passage", 2]))
        for lang in languages:
            summarize("xquad-" + lang, meta[:, 2] == lang, "exact", EXACT)
    return rows


def table(rows):
    buffer = io.StringIO()
    w = csv.DictWriter(
        buffer, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
    )
    w.writeheader()

    def cell(value):
        if value is None:
            return "NA"
        return f"{value:.8f}" if isinstance(value, float) else value

    for row in rows:
        w.writerow({k: cell(v) for k, v in row.items()})
    return buffer.getvalue()


def markdown(rows):
    index = {(r["dataset"], r["subset"], r["family"], r["mode"]): r for r in rows}

    def wapes(name, sub="all", family="exact"):
        return " | ".join(f"{index[name, sub, family, k]['wape']:.2%}" for k in ORDER)

    def pct(v):
        return "—" if v is None else f"{v:.2%}"

    def number(v):
        return "—" if v is None else f"{v:.2f}"

    def peak(name, sub):
        return index[name, sub, "exact", "balanced"]

    err = peak("external", "all")
    main = f"""# Accuracy of raw-text estimates

Balanced mode had **{err["wape"]:.2%} token-weighted absolute error** on 6,082
independent texts across {len(EXACT)} exact local tokenizer references. Of the
{err["ge20"]:,} text/profile pairs with at least 20 reference tokens,
{err["over20pct_ge20"]:.2%} missed by more than 20%. A single count can be
much less accurate than the aggregate suggests.

Each comparison uses the same input for every mode and every profile. Lower
is better. WAPE is the sum of absolute count errors divided by the total
reference tokens across all indicated text/profile pairs. There is no cancellation
of overcounts and undercounts. Longer documents and tokenizers that use more
tokens carry more weight. The last column rounds the Unicode scalar count up
after division by four.

## By input type

| Input | Texts | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    groups = [
        ("external", "all", "**Multilingual set**"),
        ("external", "chat", "MT-Bench turns"),
        ("external", "python", "HumanEval Python prompts"),
        ("external", "passage", "XQuAD passages"),
        ("external", "question", "XQuAD questions"),
        ("english", "all", "**Dolly English total**"),
        ("english", "request", "All requests"),
        ("english", "standalone", "Requests without context"),
        ("english", "context", "Requests with context"),
        ("english", "response", "Replies"),
        ("long", "all", "**Long technical total**"),
        ("long", "rust", "Rust"),
        ("long", "markdown", "Markdown"),
        ("long", "mixed", "Mixed sections"),
        ("test", "all", "Validation"),
    ]
    for name, sub, label in groups:
        main += f"| {label} | {peak(name, sub)['documents']:,} | {wapes(name, sub)} |\n"
    main += """
The multilingual set includes translations of the same passages. The long
set includes 48 mixed documents built from sections of that set's code and
Markdown plus generated JSON. The Dolly request row combines the two context
subgroups. A reply can refer to one of those requests. Rows are correlated.
These distributions are not a representative sample of production traffic.
The 1,016 validation texts were inspected during development. They include
seven trivial overlaps with earlier data, such as whitespace and single characters. The three evaluation
sets have no exact string matches with one another, development or validation.

## Individual estimates

The middle columns report absolute percentage error for pairs with at least
20 reference tokens. For shorter inputs the last column shows the mean absolute
error in **tokens**, including zero-token references. Signed bias divides total
signed error by total reference tokens. A negative bias indicates undercounting.

| Set and mode | Bias | Median | 90th percentile | 99th percentile | Short MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
    for name in ["external", "english", "long"]:
        for k in ORDER:
            r = index[name, "all", "exact", k]
            main += f"| {name} · {k} | {r['bias']:+.2%} | {pct(r['p50_ge20'])} | {pct(r['p90_ge20'])} | {pct(r['p99_ge20'])} | {number(r['short_mae'])} |\n"
    main += f"""
## By calibration reference

This table uses the 6,082 independent texts. Each family uses its [listed
representative](models.md). Only the {len(EXACT)} exact local references appear in the
main results. The last seven measure agreement with another estimator. They
cannot establish accuracy against a hosted provider. A shortcut or neighboring
model can also tokenize differently.

| Profile | Reference | Tiny | Fast | Balanced | Full | Characters / 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
"""
    for i in EXACT + PROXY:
        family, _, quality = PROFILES[i]
        main += f"| `{family}` | {quality} | {wapes('external', family=family)} |\n"
    main += """
## Scope and reproducibility

The independent sources are [XQuAD](https://github.com/google-deepmind/xquad),
[MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge/data/mt_bench)
and [HumanEval](https://github.com/openai/human-eval). All text was treated as
data. No benchmark code was executed. XQuAD contributes one question per
passage, across 12 languages, before removing duplicates. HumanEval contributes
only its prompt field. Chat turns exclude request framing.

The later [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
check uses English instructions followed by two newlines and their context
when present. Responses are separate texts. We removed exact duplicates,
including matches with the earlier sets. None of these data were used to
choose scoring rules. Only aggregate statistics are distributed.

All four modes are approximate. Short phrases, specialist vocabulary,
classical writing, unusual whitespace, encoded payloads, highly periodic
documents and isolated dense regions can cause large errors. No reported
percentile is a guarantee or a safe margin for a strict limit.

See [the complete metrics](accuracy.tsv), [data fingerprints](datasets.json),
[TokenX comparison](tokenx.md), [timings](benchmarks.md) and
[reproduction steps](../lab/README.md). Fractions in the TSV are unscaled. `NA` means
no reference counts met the condition for that metric.
"""
    return main


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    sources = (
        p
        for p in (ROOT / "src").iterdir()
        if p.is_file() and p.suffix in {".bin", ".rs"}
    )
    files = [ROOT / "build.rs", *sorted(sources)]
    fingerprints = {
        "tocolo": BASE,
        "engine": {str(p.relative_to(ROOT)): digest(p) for p in files},
        "corpora": {},
        "methods": digest(LAB / "train/methods.tsv"),
    }
    rows = []
    sets = {}
    for name in ["train", *SETS]:
        texts, meta, y = load(name)
        sets[name] = set(texts)
        if len(sets[name]) != len(texts):
            raise ValueError("Unexpected duplicates")
        fingerprints["corpora"][name] = {
            "documents": len(texts),
            "bytes": sum(len(t.encode()) for t in texts),
            "texts": DIGESTS[name],
            "groups": digest(LAB / name / "groups.json"),
            "counts": digest(LAB / name / "labels.tsv"),
        }
        if name != "train":
            rows.extend(score_set(name, texts, meta, y, evaluate(name, texts)))
    for name in ["external", "english", "long"]:
        if any(sets[name] & other for k, other in sets.items() if k != name):
            raise ValueError(f"Cross-set duplicate found in {name}")
    output("accuracy.tsv", table(rows), args.check)
    output("accuracy.md", markdown(rows), args.check)
    output("datasets.json", json.dumps(fingerprints, indent=2) + "\n", args.check)


if __name__ == "__main__":
    main()
