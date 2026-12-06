"""Cross published Grok 2 and o200k ranks and splitting rules on archived Grok usage."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import tiktoken
from score_grok_words import MULTI
from score_hosted_probes import diagnostic_texts, load_source, measured_counts, score
from score_public_usage import ROOT
from score_remaining_candidates import gateway
from score_traces import read_trace
from score_traces import score as score_requests

# Grok 2 word_split V1 as implemented by vLLM 0.14.0 (PAT_STR_B).
V1 = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
MODELS = ("grok-4.5", "grok-4.6", "grok-4.7")


def candidates(cache):
    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())["xai-org/grok-2"]
    data = (cache / pin["sha256"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError("Changed Grok rank file")
    vocab = json.loads(data)
    if vocab["word_split"] != "V1" or "pat_str" in vocab:
        raise ValueError("Unexpected Grok splitting rules")
    base = tiktoken.get_encoding("o200k_base")
    ranks = {bytes(e["bytes"]): e["token"] for e in vocab["regular_tokens"]}
    return {
        r + "_" + p: tiktoken.Encoding(
            name=r + "_" + p, pat_str=pattern, mergeable_ranks=table, special_tokens={}
        )
        for r, table in (("o200k", base._mergeable_ranks), ("grok2", ranks))
        for p, pattern in (("o200k", base._pat_str), ("v1", V1))
    }


def raw_token_evidence(args, encoders):
    revision = "86732237e10038a5be5a596547e19e3200e11a5d"
    root = (
        f"https://git.spboucher.ai/raw/doc-api/{revision}/generated/fragments/endpoints"
    )
    files = (
        (
            "xai-models-management.json",
            "58879a813e44b965807e30b3508237b7bdbabfe3d68bb473ddfc1a2db5a852d9",
        ),
        (
            "xai-inference.json",
            "7fe7daa6901afb7a7fb2a625a60d09c1fbe73245f57a1f7b3def91697f88a851",
        ),
    )
    rows = []
    for name, digest in files:
        url = f"{root}/{name}"
        data = load_source(args.sources / name, url, args.fetch)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed endpoint record: {name}")
        document = json.loads(data)
        entries = document if isinstance(document, list) else document["records"]
        (record,) = [r for r in entries if r["path"] == "/v1/tokenize-text"]
        verification = record["verification"]
        if verification["result"] != "success" or verification["http_status"] != 200:
            raise ValueError("Expected a successful tokenization")
        example = record["response"].get("live_example")
        if example:
            tokens = example["token_ids"]
            text = "".join(token["string_token"] for token in tokens)
            ids = [token["token_id"] for token in tokens]
            expected = len(ids)
        else:
            # The second archive entry reports only the count.
            text, ids, expected = "Hello world!", None, 3
        note = verification["request_note"]
        if not all(
            value in note for value in ("grok-4.3", repr(text), f"{expected} tokens")
        ):
            raise ValueError("Unexpected recorded input or model")
        rows.append(
            {
                "source": url,
                "model": "grok-4.3",
                "text": text,
                "reported_count": expected,
                "reported_token_ids": ids,
                "candidate_ids": {
                    key: enc.encode_ordinary(text) for key, enc in encoders.items()
                },
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "sources", "diagnostics", "traces", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    fixtures = ROOT / "tests/fixtures"
    manifest = json.loads((fixtures / "hosted_probe_sources.json").read_bytes())
    samples = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    encoders = candidates(args.cache)
    diagnostic_counts = {
        key: [len(enc.encode_ordinary(t)) for t in samples.values()]
        for key, enc in encoders.items()
    }
    traces = {m: {} for m in MODELS}
    for name, digest in json.loads(
        (fixtures / "trace_sources.json").read_bytes()
    ).items():
        if name.split("/")[2] in MODELS:
            model, text, actual = read_trace((name, digest), args.traces, args.fetch)
            if traces[model].setdefault(text, actual) != actual:
                raise ValueError("Inconsistent request count")
    common = set.intersection(*(set(ts) for ts in traces.values()))
    requests = {}
    diagnostics = {}
    observations = {}
    for model in MODELS:
        observed = measured_counts(
            model,
            manifest["routes"][model],
            args.diagnostics,
            samples,
            diagnostic_counts["o200k_o200k"],
            args.fetch,
        )
        observations[model] = observed
        diagnostics[model] = {
            key: score(samples, counts, observed)
            for key, counts in diagnostic_counts.items()
        }
        requests[model] = {}
        for key, enc in encoders.items():
            actual = traces[model]
            counts = {t: len(enc.encode_ordinary(t)) for t in actual}
            requests[model][key] = score_requests(counts, actual, common)
    replies = []
    for source, receipt, text, reported in gateway(args, MULTI):
        replies.append(
            {
                "source": source,
                "receipt": receipt,
                "reported": reported,
                "predictions": {
                    key: len(enc.encode_ordinary(text)) for key, enc in encoders.items()
                },
            }
        )
    paired = {}
    for a, b in combinations(MODELS, 2):
        names = observations[a].keys() & observations[b].keys()
        paired[f"{b} minus {a}"] = {
            "diagnostic_count_differences": dict(
                sorted(
                    Counter(
                        observations[b][n] - observations[a][n] for n in names
                    ).items()
                )
            ),
            "shared_request_count_differences": dict(
                sorted(Counter(traces[b][t] - traces[a][t] for t in common).items())
            ),
        }
    report = {
        "grok_4_3_raw_tokenize_text": raw_token_evidence(args, encoders),
        "common_long_requests": len(common),
        "paired_routes": paired,
        "diagnostics": diagnostics,
        "requests": requests,
        "multi_agent_replies": replies,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
