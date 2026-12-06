"""Replay complete requests with mistral-common against the local Rust library."""

import argparse
from collections import Counter as Histogram
import hashlib
import json
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from mistral_common.protocol.instruct.chunk import ImageChunk
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.speech.request import SpeechRequest
from mistral_common.tokens.tokenizers.audio import Audio
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from score_hosted_probes import diagnostic_texts, measured_counts, score
from score_public_usage import ROOT, Counter
from score_traces import REVISION, read_trace

SHAPES = [
    (1, 1),
    (28, 28),
    (29, 28),
    (28, 29),
    (57, 57),
    (640, 480),
    (480, 640),
    (1539, 28),
    (1540, 1540),
    (1541, 29),
    (29, 1541),
    (3080, 57),
    (3080, 59),
    (1, 8192),
    (8192, 1),
]
EXAMPLES = ["", "Hello", "  a  ", "[INST]", "文\n", "a</s>b"]


def check(count, expected, quality):
    if (count["tokens"], count["quality"]) != (expected, quality):
        raise ValueError(f"expected {(expected, quality)}, got {count}")


def verify_chat(sdk, counter, texts, quality):
    def length(text):
        request = ChatCompletionRequest(messages=[{"role": "user", "content": text}])
        return len(sdk.encode_chat_completion(request).tokens)

    expected = {}
    for text in texts:
        n = length(text)
        check(counter.user_message(text), n, quality)
        if text in EXAMPLES:
            expected[text] = n
    return expected


def verify_images(sdk, counter):
    result = {}
    for w, h in SHAPES:
        image = ImageChunk(image=Image.new("RGB", (w, h)))
        encoded = sdk.instruct_tokenizer.image_encoder(image)
        n = len(encoded.tokens)
        check(counter.image(w, h), n, "formula")
        result[f"{w}x{h}"] = n
    return result


def verify_speech(sdk, counter, texts, audio_config, quality):
    voices = sorted(audio_config["voice_num_audio_tokens"])
    voice_examples = {}
    for text in dict.fromkeys([*texts, *EXAMPLES]):
        for voice in voices:
            req = SpeechRequest(input=text, voice=voice)
            n = len(sdk.encode_speech_request(req).tokens)
            check(counter.speech_request(text, voice), n, quality)
            if text == "Hello":
                voice_examples[voice] = n
    sizes = sorted(
        {
            max(0, k * 1920 + d)
            for k in (0, 1, 3, 7, 14, 25, 50, 201, 375)
            for d in (-1, 0, 1)
        }
    )
    audio_examples = {}
    for size in sizes:
        audio = Audio(
            np.zeros(size, dtype=np.float32), sampling_rate=24000, format="wav"
        )
        encoded = sdk.instruct_tokenizer.audio_encoder.encode_audio_for_speech_request(
            audio, None
        )
        check(counter.audio(size, 24000, "input"), len(encoded.tokens), "formula")
        audio_examples[str(size)] = len(encoded.tokens)
    return {
        "preset_requests": len(set(texts + EXAMPLES)) * len(voices),
        "hello_by_voice": voice_examples,
        "reference_samples_to_positions": audio_examples,
    }


def verify_large4_receipts(cache, directory, fetch):
    manifest = json.loads((ROOT / "tests/fixtures/trace_sources.json").read_bytes())
    counts = {}
    hosted_id = "mistralai/mistral-large-4-0"
    with (
        Counter("mistral-large-4", cache=cache) as counter,
        Counter(hosted_id, cache=cache) as hosted,
    ):
        for name, digest in manifest.items():
            if name.split("/")[2] != "mistral-large-4-0":
                continue
            _, text, observed = read_trace((name, digest), directory, fetch)
            events = [
                json.loads(line)
                for line in (directory / name).read_bytes().splitlines()
                if line.strip()
            ]
            first = next(
                i
                for i, event in enumerate(events)
                if event.get("event") == "request" and event["attempt"] == 1
            )
            if events[first + 1].get("served_by") != "Mistral":
                raise ValueError("Unexpected hosted provider")
            check(hosted.user_message(text), observed, "estimate")
            predicted = counter.user_message(text)["tokens"]
            if counts.setdefault(text, (observed, predicted)) != (observed, predicted):
                raise ValueError("Conflicting receipts for the same Large 4 prompt")
    if not counts:
        raise ValueError("Missing Mistral Large 4 traces")
    return {
        "source_revision": REVISION,
        "identifier": "mistral-large-4",
        "distinct_prompts": len(counts),
        "hosted_id": hosted_id,
        "hosted_matches": len(counts),
        "observed_minus_sdk_estimate": dict(
            sorted(
                Histogram(
                    observed - predicted for observed, predicted in counts.values()
                ).items()
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing public diagnostic fixtures and archived traces",
    )
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    fixtures = ROOT / "tests/fixtures"
    suites = {
        name: [
            r["text"] for r in json.loads((fixtures / (name + ".json")).read_bytes())
        ]
        for name in ("common_prompts", "tokenizer_edges")
    }
    manifest = json.loads((fixtures / "hosted_probe_sources.json").read_bytes())
    samples = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    suites["diagnostics"] = list(samples.values())
    shared = [text for suite in suites.values() for text in suite]
    with Counter("gpt-4o") as control:
        baseline = [control.text(text)["tokens"] for text in samples.values()]
    results = {
        "sdk_version": version("mistral-common"),
        "shared_suite_sizes": {k: len(v) for k, v in suites.items()},
        "checkpoints": {},
    }
    for repo, pin in pins.items():
        template = pin.get("user_template", {})
        if template.get("style") != "mistral_tekken" and "speech_voices" not in pin:
            continue
        path = (args.cache / pin["sha256"]).resolve()
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError(f"Unexpected tokenizer for {repo}")
        cfg = json.loads(data)
        literals = [t["token_str"] for t in cfg["special_tokens"]]
        texts = list(dict.fromkeys(shared + EXAMPLES + literals))
        routes = template.get("models", [repo, "voxtral-mini-tts-2603"])
        row = {
            "revision": pin["revision"],
            "tokenizer_sha256": pin["sha256"],
            "models": routes,
            "distinct_texts": len(texts),
            "special_literals": len(literals),
        }
        with TemporaryDirectory() as temp, ExitStack() as stack:
            filename = Path(temp) / "tekken.json"
            filename.symlink_to(path)
            sdk = MistralTokenizer.from_file(filename)
            raw = sdk.instruct_tokenizer.tokenizer
            expected = [len(raw.encode(t, bos=False, eos=False)) for t in texts]
            for model in routes:
                counter = stack.enter_context(Counter(model, cache=args.cache))
                quality = "exact" if model == repo else "estimate"
                for text, n in zip(texts, expected, strict=True):
                    check(counter.text(text), n, quality)
                if model in manifest["routes"]:
                    observed = measured_counts(
                        model,
                        manifest["routes"][model],
                        args.diagnostics,
                        samples,
                        baseline,
                        args.fetch,
                    )
                    counts = [counter.text(text)["tokens"] for text in samples.values()]
                    row.setdefault("hosted_raw_diagnostics", {})[model] = score(
                        samples, counts, observed
                    )
                if template:
                    row["chat_known_answers"] = verify_chat(
                        sdk, counter, texts, quality
                    )
                if model in pin.get("vision_models", []):
                    row["image_positions"] = verify_images(sdk, counter)
                if "speech_voices" in pin:
                    row["speech"] = verify_speech(
                        sdk, counter, shared, cfg["audio"], quality
                    )
        results["checkpoints"][repo] = row
    results["large4_hosted_receipts"] = verify_large4_receipts(
        args.cache, args.traces, args.fetch
    )
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
