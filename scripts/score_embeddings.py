"""Replay text-only embedding usage from public integration-test cassettes."""

import argparse
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from importlib import metadata, resources
from pathlib import Path

import sentencepiece
import yaml
from score_public_usage import ROOT, Counter
from score_responses import blob
from sentencepiece import sentencepiece_model_pb2

PYDANTIC = "e2a2da21618b51f292955c0e2e4d4014f0b78177"
RUBY = "968f2a73b74e8f13c5e3ec08fb6e0bf07fe47661"
LLM = "bb8987c66cb4a76787252ee068a2b60cfa515c35"
TRACELOOP = "b870d8afabc40dc804cbdf3601be73cd20d5db3b"
COOKBOOK = "34edeec9f83c1e8ee155a7c2f7d8878c7f0d002b"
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


def mistral_vocabulary_audit():
    directory = resources.files("mistral_common").joinpath("data")
    result = {}
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if ".model.v" not in path.name:
            continue
        data = path.read_bytes()
        model = sentencepiece_model_pb2.ModelProto.FromString(data)
        normal = model.SentencePiece.NORMAL
        byte = model.SentencePiece.BYTE
        ordinary = [
            (p.piece, p.score, p.type) for p in model.pieces if p.type in (normal, byte)
        ]
        serialized = json.dumps(
            ordinary, ensure_ascii=False, separators=(",", ":")
        ).encode()
        processor = sentencepiece.SentencePieceProcessor(model_proto=data)
        result[path.name] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "ordered_ordinary_and_byte_sha256": hashlib.sha256(serialized).hexdigest(),
            "normalizer_sha256": hashlib.sha256(
                model.normalizer_spec.SerializeToString()
            ).hexdigest(),
            "ordinary_pieces": sum(p.type == normal for p in model.pieces),
            "byte_pieces": sum(p.type == byte for p in model.pieces),
            "user_defined_pieces": sum(
                p.type == model.SentencePiece.USER_DEFINED for p in model.pieces
            ),
            "literal_reference_doc_19_tokens": len(
                processor.encode("[REFERENCE_DOC_19]")
            ),
        }
    if (
        len(result) != 5
        or len(
            {
                (row["ordered_ordinary_and_byte_sha256"], row["normalizer_sha256"])
                for row in result.values()
            }
        )
        != 1
    ):
        raise ValueError("Mistral SentencePiece vocabulary or normalization differs")
    return {
        "mistral_common_version": metadata.version("mistral-common"),
        "files": result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("pydantic", "ruby", "llm", "cache", "output"):
        p.add_argument(f"--{label}", type=Path, required=True)
    p.add_argument("--traceloop", required=True, type=Path)
    p.add_argument("--cookbook", required=True, type=Path)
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
    sources.append(
        (
            args.traceloop,
            TRACELOOP,
            "packages/opentelemetry-instrumentation-mistralai/tests/cassettes/test_embeddings",
            ("test_mistral",),
        )
    )
    notebook = "mistral/embeddings/embeddings.ipynb"
    cells = json.loads(blob(args.cookbook, COOKBOOK, notebook))["cells"]
    texts = ("Embed this sentence.", "As well as this one.")
    if not all(
        text in "".join(cells[2]["source"]) for text in texts
    ) or "prompt_tokens=15" not in "".join(cells[3]["source"]):
        raise ValueError("Unexpected Mistral cookbook request or response")
    by_model["mistral-embed"][texts].append((15, notebook))
    for checkout, rev, directory, prefixes in sources:
        for model, texts, total, path in read_cases(checkout, rev, directory, prefixes):
            if type(total) is not int or total < 1:
                raise ValueError(f"Missing valid input total in {path}")
            by_model[model][texts].append((total, path))
    report = {
        "revisions": {
            "pydantic": PYDANTIC,
            "ruby": RUBY,
            "llm": LLM,
            "traceloop": TRACELOOP,
            "mistral_cookbook": COOKBOOK,
        },
        "models": {},
    }
    with Counter("gpt-4o") as baseline:
        for model, groups in sorted(by_model.items()):
            with Counter(model, cache=args.cache) as counter:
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
                if model == "mistral-embed":
                    for row in results:
                        framing = 2 * len(row["texts"])
                        row["candidate_with_frame"] = row["raw_candidate"] + framing
                        row["generic_with_frame"] = row["raw_generic"] + framing
                report["models"][model] = {
                    "candidate": model,
                    "method": method,
                    "requests": results,
                }

    report["mistral_vocabulary_audit"] = mistral_vocabulary_audit()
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
