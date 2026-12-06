"""Count the exact Gemini Embedding 2 payloads in public RubyLLM and Braintrust fixtures."""

import argparse
import base64
import hashlib
import io
import json
import tempfile
import wave
from pathlib import Path

import yaml
from score_public_usage import Counter
from score_responses import blob

RUBY = "968f2a73b74e8f13c5e3ec08fb6e0bf07fe47661"
BRAINTRUST = "f626c6fd4e630ed544606f6db16c79650008cc8d"
MODEL = "gemini-embedding-2"


def ruby_record(repo, route, suffix):
    path = f"spec/fixtures/vcr_cassettes/embedding_multimodal_embeddings_{route}_{suffix}.yml"
    (item,) = yaml.safe_load(blob(repo, RUBY, path))["http_interactions"]
    if item["response"]["status"]["code"] != 200:
        raise ValueError(path)
    return (
        path,
        json.loads(item["request"]["body"]["string"]),
        json.loads(item["response"]["body"]["string"]),
    )


def media(repo, counter, folder):
    rows = []
    for suffix in (
        "embeds_an_image_alongside_text",
        "embeds_ruby_wav",
        "embeds_sample_pdf",
    ):
        path, req, resp = ruby_record(
            repo, "openrouter_google_gemini-embedding-2", suffix
        )
        if (
            req["model"] != "google/" + MODEL
            or resp["model"] != MODEL
            or resp["provider"] != "Google"
        ):
            raise ValueError(path)
        (message,) = req["input"]
        parts = message["content"]
        text = sum(
            counter.text(p["text"])["tokens"] for p in parts if p["type"] == "text"
        )
        (part,) = [p for p in parts if p["type"] != "text"]
        kind = part["type"]
        if kind == "input_file":
            data = part[kind]["data"].removeprefix("data:application/pdf;base64,")
            target = folder / "sample.pdf"
        elif kind == "input_audio":
            data = part[kind]["data"].removeprefix("data:audio/wav;base64,")
            target = folder / "ruby.wav"
        else:
            data = part["image_url"]["url"].removeprefix("data:image/png;base64,")
            target = folder / "ruby.png"
        raw = base64.b64decode(data, validate=True)
        target.write_bytes(raw)
        dimensions = {}
        if kind == "input_file":
            result = counter.pdf(target)
            dimensions["pages"] = result["pages"]
        elif kind == "input_audio":
            with wave.open(io.BytesIO(raw)) as wav:
                block = wav.getnchannels() * wav.getsampwidth()
                samples = len(wav.readframes(wav.getnframes())) // block
                dimensions.update(frames=samples, sample_rate=wav.getframerate())
            result = counter.wav_file(target, "input")
            if result != counter.audio(samples, dimensions["sample_rate"], "input"):
                raise ValueError("WAVE and PCM disagree")
        else:
            result = counter.count(
                {"op": "image_file", "path": str(target), "detail": "auto"}
            )
        observed = resp["usage"]["prompt_tokens"]
        if text + result["tokens"] != observed:
            raise ValueError(path)
        rows.append(
            {
                "fixture": path,
                "payload_sha256": hashlib.sha256(raw).hexdigest(),
                **dimensions,
                "text_tokens": text,
                "media": result,
                "observed_total": observed,
            }
        )
    path, req, resp = ruby_record(
        repo, "gemini_gemini-embedding-2", "embeds_an_image_alongside_text"
    )
    (request,) = req["requests"]
    caption, image = request["content"]["parts"]
    digest = hashlib.sha256(
        base64.b64decode(image["inline_data"]["data"], validate=True)
    ).hexdigest()
    usage = resp["usageMetadata"]
    modalities = {p["modality"]: p["tokenCount"] for p in usage["promptTokenDetails"]}
    if (
        request["model"] != "models/" + MODEL
        or digest != rows[0]["payload_sha256"]
        or modalities
        != {
            "TEXT": counter.text(caption["text"])["tokens"],
            "IMAGE": rows[0]["media"]["tokens"],
        }
        or sum(modalities.values()) != usage["promptTokenCount"]
    ):
        raise ValueError(path)
    rows.append(
        {
            "fixture": path,
            "payload_sha256": digest,
            "observed_by_modality": modalities,
            "observed_total": usage["promptTokenCount"],
        }
    )
    return rows


def text_batch(repo, counter):
    rows = []
    for suffix in ("", "_vertex"):
        path = f"py/src/braintrust/integrations/google_genai/cassettes/latest/test_embed_content_batch_usage{suffix}.yaml"
        (item,) = yaml.safe_load(blob(repo, BRAINTRUST, path))["interactions"]
        request = item["request"]
        response = json.loads(item["response"]["body"]["string"])
        if (
            not request["uri"].endswith("/" + MODEL + ":batchEmbedContents")
            or item["response"]["status"]["code"] != 200
        ):
            raise ValueError(path)
        texts = []
        for entry in json.loads(request["body"])["requests"]:
            (part,) = entry["content"]["parts"]
            texts.append(part["text"])
        actual = [counter.text(t)["tokens"] for t in texts]
        observed = response["usageMetadata"]["promptTokenCount"]
        if sum(actual) != observed:
            raise ValueError(path)
        rows.append(
            {
                "fixture": path,
                "texts": texts,
                "local_counts": actual,
                "observed_batch_total": observed,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ruby", "braintrust", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with (
        Counter(MODEL, cache=args.cache) as counter,
        tempfile.TemporaryDirectory() as tmp,
    ):
        if "missing_asset" in counter.text("")["method"]:
            raise ValueError("Install the model's text tokenizer")
        result = {
            "ruby_revision": RUBY,
            "braintrust_revision": BRAINTRUST,
            "media": media(args.ruby, counter, Path(tmp)),
            "text_batches": text_batch(args.braintrust, counter),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
