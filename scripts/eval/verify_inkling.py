"""Check local Inkling checkpoint and Tinker counts against the published SDK and tokenizers."""

import argparse
import base64
import hashlib
import json
import random
import string
from importlib.metadata import version
from pathlib import Path

from compare_proxies import ROOT, Counter, read
from score_hosted_probes import diagnostic_texts
from tml_renderers.tokenizers import H200kBaseChatTokenizer, O200kBaseChatTokenizer
from tokenizers import Tokenizer


def ranks_match(sdk, path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Incorrect published vocabulary")
    lines = data.splitlines()
    ordinary = 0
    marker_differences = []
    for index, line in enumerate(lines):
        piece, rank = line.split()
        if index != int(rank):
            raise ValueError(f"Unexpected rank ordering at {index}")
        token = base64.b64decode(piece, validate=True)
        reference = sdk.decode_bytes([index])
        if sdk.decode_special(index) is not None:
            if token != reference:
                marker_differences.append(
                    {
                        "id": index,
                        "checkpoint": token.decode(),
                        "sdk": reference.decode(),
                    }
                )
        else:
            if token != reference:
                raise ValueError(f"SDK ordinary rank mismatch at {index}")
            ordinary += 1
    return {
        "ordinary_ranks_verified": ordinary,
        "control_ids": len(lines) - ordinary,
        "control_name_differences": marker_differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "diagnostics", "o200k-ranks", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--fetch", action="store_true", help="Download public diagnostics if missing"
    )
    args = parser.parse_args()
    if version("tml-renderers") != "0.5.0":
        raise ValueError("Install tml-renderers==0.5.0")
    fix = ROOT / "tests/fixtures"
    suites = {
        name: [p["text"] for p in read(fix / (name + ".json"))]
        for name in ("common_prompts", "tokenizer_edges")
    }
    suites["diagnostics"] = list(
        diagnostic_texts(
            args.diagnostics, read(fix / "hosted_probe_sources.json"), args.fetch
        ).values()
    )
    suites["regression_vectors"] = read(fix / "vectors.json")["texts"]
    rng = random.Random(20261205)
    pieces = [
        " a",
        "zzz",
        "'ll",
        "9",
        "12345",
        "ß",
        "中",
        "かな",
        "한",
        "م",
        "अ",
        "𐐨",
        "👩🏽‍💻",
        "e\u0301",
        "\x00",
        "\r\n",
        " .",
        "<|",
        "foo_bar",
    ]
    probes = ["".join(rng.choices(pieces, k=rng.randint(1, 80))) for _ in range(512)]
    pins = read(ROOT / "data/artifacts.json")
    report = {"sdk_version": version("tml-renderers"), "families": {}}
    for gen, models, sdk in [
        ("o200k_base_chat", ["Inkling", "Inkling-Small"], O200kBaseChatTokenizer()),
        (
            "h200k_base_chat",
            ["Inkling-2-Small", "Inkling-2-Mini"],
            H200kBaseChatTokenizer(),
        ),
    ]:
        if gen == "h200k_base_chat":
            digest = pins["thinkingmachines/h200k_base_chat"]["sha256"]
            rank_file = args.cache / digest
        else:
            digest = "bc253fd2b702f7a6da7105eaa8f3463b2f1247e83614f23e5323b921088bed2a"
            rank_file = args.o200k_ranks
        row = {
            "rank_file_sha256": digest,
            "vocabulary": ranks_match(sdk, rank_file, digest),
            "models": models,
            "suites": {},
        }
        for short in models:
            name = "thinkingmachines/" + short
            hf = Tokenizer.from_file(str(args.cache / pins[name]["sha256"]))
            hf.no_padding()
            hf.no_truncation()
            markers = sorted(
                set(sdk.all_special_tokens)
                | {v.content for v in hf.get_added_tokens_decoder().values()}
            )
            with (
                Counter(name, cache=args.cache, exact_text=True) as checkpoint,
                Counter("tinker/" + name, cache=args.cache, exact_text=True) as service,
            ):
                for label, texts in {
                    **suites,
                    "literal_markers": markers,
                    "seeded_mixed_text": probes,
                    "long_inputs": [
                        " " * 25_001,
                        "+" * 25_001,
                        "chffffz" * 8193,
                        "e\u0301" * 32_769,
                        "a" * 400_001,
                        "漢👩🏽‍💻_" * 8193,
                    ],
                    "punctuation_runs": [
                        " " + symbol * n
                        for symbol in string.punctuation
                        for n in range(1, 50)
                    ],
                }.items():
                    sdk_counts, hf_counts = [], []
                    for i, text in enumerate(texts):
                        n = len(sdk.encode_ordinary(text))
                        m = len(hf.encode(text, add_special_tokens=False).ids)
                        if (
                            service.text(text)["tokens"] != n
                            or checkpoint.text(text)["tokens"] != m
                        ):
                            raise ValueError(
                                f"Native count mismatch on {short} {label}[{i}]"
                            )
                        sdk_counts.append(n)
                        hf_counts.append(m)
                    result = {
                        "inputs": len(texts),
                        "tinker_matches_sdk": len(texts),
                        "checkpoint_matches_hf": len(texts),
                        "sdk_and_checkpoint_counts_differ": sum(
                            a != b for a, b in zip(sdk_counts, hf_counts, strict=True)
                        ),
                    }
                    if label in suites:
                        result["tinker_counts"] = sdk_counts
                        result["checkpoint_counts"] = hf_counts
                    if result != row["suites"].setdefault(label, result):
                        raise ValueError(f"Different {gen} results across model IDs")
        report["families"][gen] = row
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
