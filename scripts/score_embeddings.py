"""Replay text-only embedding usage from public integration-test cassettes."""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import sentencepiece
import yaml
from score_public_usage import ROOT, Counter
from score_responses import blob

PYDANTIC = "e2a2da21618b51f292955c0e2e4d4014f0b78177"
RUBY = "968f2a73b74e8f13c5e3ec08fb6e0bf07fe47661"
LLM = "bb8987c66cb4a76787252ee068a2b60cfa515c35"
GEMMA2 = "google/gemma_pytorch-gemma2"


def recorded_body(message):
    if "parsed_body" in message:
        return message["parsed_body"]
    body = message["body"]
    if isinstance(body, dict):
        body = body["string"]
    if isinstance(body, bytes) and body.startswith(b"\x1f\x8b"):
        body = gzip.decompress(body)
    return json.loads(body)


def read_cases(checkout, revision, directory, prefixes):
    names = subprocess.check_output(
        ["git", "-C", checkout, "ls-tree", "-r", "--name-only", revision, directory],
        text=True,
    ).splitlines()
    for path in names:
        if not Path(path).name.startswith(prefixes):
            continue
        tape = yaml.safe_load(blob(checkout, revision, path))
        for interaction in tape.get("http_interactions", tape.get("interactions", [])):
            req, res = interaction["request"], interaction["response"]
            if res["status"]["code"] != 200:
                raise ValueError(f"Unexpected response status in {path}")
            body, result = recorded_body(req), recorded_body(res)
            uri = req["uri"]
            if "/gemini-embedding-001:predict" in uri:
                for item, pred in zip(
                    body["instances"], result["predictions"], strict=True
                ):
                    stats = pred["embeddings"]["statistics"]
                    if stats["truncated"]:
                        raise ValueError(f"Truncated input in {path}")
                    yield (
                        "gemini-embedding-001",
                        (item["content"],),
                        stats["token_count"],
                        path,
                    )
            elif "/gemini-embedding-2:" in uri:
                texts = []
                for item in body.get("requests", [body]):
                    parts = item["content"]["parts"]
                    if len(parts) != 1 or set(parts[0]) != {"text"}:
                        raise ValueError(f"Unexpected non-text input in {path}")
                    texts.append(parts[0]["text"])
                yield (
                    "gemini-embedding-2",
                    tuple(texts),
                    result["usageMetadata"]["promptTokenCount"],
                    path,
                )
            elif body.get("model") == "mistral-embed":
                inputs = body["input"]
                texts = (inputs,) if isinstance(inputs, str) else tuple(inputs)
                yield "mistral-embed", texts, result["usage"]["prompt_tokens"], path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("pydantic", "ruby", "llm", "cache", "output"):
        p.add_argument(f"--{label}", type=Path, required=True)
    args = p.parse_args()
    by_model = defaultdict(lambda: defaultdict(list))
    sources = [
        (
            args.pydantic,
            PYDANTIC,
            "tests/cassettes/test_embeddings",
            ("test_google_task_prefix", "TestGoogle.test_vertex_query."),
        ),
        (
            args.ruby,
            RUBY,
            "spec/fixtures/vcr_cassettes",
            (
                "embedding_multimodal_embeddings_gemini_gemini-embedding-2_embeds_text_",
                "embedding_basic_functionality_mistral_mistral-embed_",
            ),
        ),
        (
            args.llm,
            LLM,
            "tests/cassettes/test_gemini",
            ("test_embedding[gemini-embedding-2", "test_embedding_batch."),
        ),
    ]
    for checkout, rev, directory, prefixes in sources:
        for model, texts, total, path in read_cases(checkout, rev, directory, prefixes):
            if type(total) is not int or total < 1:
                raise ValueError(f"Missing valid input total in {path}")
            by_model[model][texts].append((total, path))
    report = {
        "revisions": {"pydantic": PYDANTIC, "ruby": RUBY, "llm": LLM},
        "models": {},
    }
    with Counter("gpt-4o") as baseline:
        for model, groups in sorted(by_model.items()):
            # This Mistral tokenizer is a separately reported candidate only.
            candidate = (
                "mistralai/Mistral-7B-Instruct-v0.3"
                if model == "mistral-embed"
                else model
            )
            with Counter(candidate, cache=args.cache) as counter:
                method = counter.text("")["method"]
                if "missing_asset" in method:
                    raise ValueError(f"Missing tokenizer for {model}")
                results = []
                for texts, observations in sorted(groups.items()):
                    totals = {n for n, _ in observations}
                    if len(totals) != 1:
                        raise ValueError(f"Conflicting observations for {model}")
                    results.append(
                        {
                            "texts": texts,
                            "observed": totals.pop(),
                            "raw_candidate": sum(
                                counter.text(t)["tokens"] for t in texts
                            ),
                            "raw_generic": sum(
                                baseline.text(t)["tokens"] for t in texts
                            ),
                            "records": [path for _, path in sorted(observations)],
                        }
                    )
                report["models"][model] = {
                    "candidate": candidate,
                    "method": method,
                    "requests": results,
                }

    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())[GEMMA2]
    model_bytes = (args.cache / pin["sha256"]).read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != pin["sha256"]:
        raise ValueError("Gemma 2 reference file checksum mismatch")
    reference = sentencepiece.SentencePieceProcessor(model_proto=model_bytes)
    corpora = {}
    with Counter("gemini-embedding-2", cache=args.cache) as counter:
        for corpus in ("common_prompts", "tokenizer_edges"):
            cases = json.loads((ROOT / f"tests/fixtures/{corpus}.json").read_bytes())
            for case in cases:
                if counter.text(case["text"])["tokens"] != len(
                    reference.encode(case["text"])
                ):
                    raise ValueError(f"Local SentencePiece mismatch in {case['id']}")
            corpora[corpus] = len(cases)
    report["gemma2_local_reference_matches"] = corpora
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
