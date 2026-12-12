"""Compare the installed counters with checkpoint tokenizers using the shared text suites."""

import argparse
import hashlib
import json
from pathlib import Path

import sentencepiece
from score_hosted_probes import diagnostic_texts
from score_public_usage import ROOT, Counter
from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "diagnostics", "ergo-sentencepiece", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch missing public diagnostic prompts"
    )
    args = parser.parse_args()
    fixtures = ROOT / "tests/fixtures"
    suites = {
        s: {
            x["id"]: x["text"]
            for x in json.loads((fixtures / (s + ".json")).read_bytes())
        }
        for s in ("common_prompts", "tokenizer_edges")
    }
    manifest = json.loads((fixtures / "hosted_probe_sources.json").read_bytes())
    suites["diagnostics"] = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    models = json.loads((ROOT / "data/featured_models.json").read_bytes())
    sp_bytes = args.ergo_sentencepiece.read_bytes()
    sp_sha = hashlib.sha256(sp_bytes).hexdigest()
    if sp_sha != "8146667a1240dd1078cb744fed064230b0d86fdfeda5321d749cb9109a9e5431":
        raise ValueError("Unexpected Ergo SentencePiece digest")
    ergo = sentencepiece.SentencePieceProcessor(model_proto=sp_bytes)
    report = {
        "ergo_sentencepiece_sha256": sp_sha,
        "prompt_counts": {k: len(v) for k, v in suites.items()},
        "models": {},
        "prompt_ids": {k: list(v) for k, v in suites.items()},
        "counts_by_tokenizer_sha256": {},
    }
    for model, spec in models.items():
        if "artifact" not in spec:
            continue
        pin = pins[spec["artifact"]]
        path = args.cache / pin["sha256"]
        if pin.get("format") == "deberta_transformers_5_23":
            from deberta_reference import deberta_tokenizer

            tokenizer = deberta_tokenizer(path)

            def encode(text, tokenizer=tokenizer):
                return tokenizer.encode(text, add_special_tokens=False).ids

        elif pin.get("format") == "sentencepiece":
            tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(path))
            encode = tokenizer.encode
        elif pin.get("format") == "tiktoken" and pin.get("chunking") in (None, "kimi"):
            from tiktoken import Encoding
            from tiktoken.load import load_tiktoken_bpe

            tokenizer = Encoding(
                name=model,
                pat_str=pin["pattern"],
                mergeable_ranks=load_tiktoken_bpe(str(path)),
                special_tokens={},
            )
            # The longest consecutive run in these shared fixtures fits Moonshot's 25k window.
            encode = tokenizer.encode_ordinary
        elif pin.get("format") == "tekken":
            from mistral_common.tokens.tokenizers.tekken import Tekkenizer

            tokenizer = Tekkenizer.from_file(path)

            def encode(text, tokenizer=tokenizer):
                return tokenizer.encode(text, bos=False, eos=False)

        else:
            tokenizer = Tokenizer.from_file(str(path))
            if pin.get("format") == "canary_salm":
                from tokenizers import AddedToken

                tokenizer.add_special_tokens(
                    [AddedToken("<|audioplaceholder|>", special=True)]
                )
            tokenizer.no_padding()
            tokenizer.no_truncation()

            def encode(text, tokenizer=tokenizer):
                return tokenizer.encode(text, add_special_tokens=False).ids

        with Counter(model, cache=args.cache) as counter:
            quality = "exact" if spec["backend"] == "artifact" else "estimate"
            method = counter.text("")["method"]
            if "missing_asset" in method:
                raise ValueError(f"Missing tokenizer for {model}")
            matches = {}
            counts = {}
            for suite, prompts in suites.items():
                counts[suite] = []
                for i, text in prompts.items():
                    want = len(encode(text))
                    counts[suite].append(want)
                    if (
                        spec["artifact"].startswith("Amazon-FMR/")
                        and len(ergo.encode(text)) != want
                    ):
                        raise ValueError(
                            f"Ergo SentencePiece mismatch on {suite} input {i}"
                        )
                    if counter.text(text) != {
                        "tokens": want,
                        "method": method,
                        "quality": quality,
                        "unit": "tokens",
                    }:
                        raise ValueError(
                            f"Native mismatch for {model} on {suite} input {i}"
                        )
                matches[suite] = len(prompts)
            if counts != report["counts_by_tokenizer_sha256"].setdefault(
                pin["sha256"], counts
            ):
                raise ValueError(
                    "Models sharing tokenizer bytes produced different counts"
                )
            if model == "Amazon-FMR/Ergo":
                markers = [
                    e["content"] for e in json.loads(path.read_bytes())["added_tokens"]
                ]
                marker_matches = 0
                for text in markers:
                    want = len(encode(text))
                    if counter.text(text)["tokens"] != want:
                        raise ValueError(f"Ergo marker mismatch for {text!r}")
                    marker_matches += len(ergo.encode(text)) == want
                report["ergo_added_token_literals"] = {
                    "checked": len(markers),
                    "matching_hf_json": len(markers),
                    "matching_standalone_sentencepiece": marker_matches,
                }
            report["models"][model] = {
                "quality": quality,
                "method": method,
                "tokenizer_sha256": pin["sha256"],
                "matches": matches,
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
