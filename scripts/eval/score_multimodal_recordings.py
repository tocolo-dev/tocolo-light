"""Replay pinned RubyLLM recordings with modality-level audio usage and shared text prompts."""

import argparse
import base64
import hashlib
import json
import subprocess
import tempfile
import wave
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from compare_proxies import ROOT, Counter, read
from score_nova2_recordings import CassetteLoader, body
from score_sdk_recordings import git
from tocolo import model_info

REV = "a450bbe4496420904f192004f2b533cc6a93cf0f"
PREFIX = "spec/fixtures/vcr_cassettes"
CONTROL = "What is the capital of France?"
GENERATIONS = {
    "returns_raw_responses": CONTROL,
    "can_have_a_basic_conversation": "What's 2 + 2?",
    "can_handle_multi-turn_conversations": "Who is the creator of the programming language Ruby?",
}
ROUTES = {
    "anthropic_claude-haiku-4-5": "claude-haiku-4-5-20251001",
    "gemini_gemini-2_5-flash": "gemini-2.5-flash",
    "vertexai_gemini-2_5-flash": "gemini-2.5-flash",
    "openai_gpt-5_6-luna": "gpt-5.6-luna",
    "moonshot_kimi-k3": "kimi-k3",
}


def records(repo, name):
    path = f"{PREFIX}/{name}.yml"
    raw = git(repo, "show", f"{REV}:{path}")
    for item in yaml.load(raw, Loader=CassetteLoader)["http_interactions"]:
        uri = item["request"]["uri"]
        if urlsplit(uri).hostname == "oauth2.googleapis.com":
            continue
        if item["response"]["status"]["code"] != 200:
            raise ValueError(path)
        yield (
            uri,
            json.loads(body(item["request"]["body"])),
            json.loads(body(item["response"]["body"])),
        )


def prompt_record(repo, fixture, model, expected_text, cache):
    uri, request, response = next(records(repo, fixture))
    request = request.get("generateContentRequest", request)
    wire_model = request.get("model") or uri.rsplit("/models/", 1)[-1].split(":")[0]
    if wire_model.rsplit("/", 1)[-1].lower() != model.lower():
        raise ValueError(f"Unexpected input model in {fixture}")
    messages = request.get("contents", request.get("messages", request.get("input")))
    (message,) = messages
    payload = message.get("content", message.get("parts"))
    if isinstance(payload, list):
        (part,) = payload
        payload = part["text"]
    if message["role"] != "user" or payload != expected_text:
        raise ValueError(f"Different input in {fixture}")
    if any(
        k in request for k in ("system", "systemInstruction", "tools", "instructions")
    ):
        raise ValueError("Unexpected framing")
    if "usageMetadata" in response:
        total = response["usageMetadata"]["promptTokenCount"]
    elif "usage" in response:
        usage = response["usage"]
        total = usage.get("prompt_tokens", usage.get("input_tokens"))
        total += usage.get("cache_creation_input_tokens", 0) + usage.get(
            "cache_read_input_tokens", 0
        )
    elif "data" in response:
        total = response["data"]["total_tokens"]
    else:
        total = response.get("totalTokens", response.get("input_tokens"))
    if not isinstance(total, int):
        raise TypeError(f"Missing input count in {fixture}")
    with Counter(model, cache=cache) as counter, Counter("gpt-4o") as generic:
        raw = counter.text(payload)
        if "proxy" in raw["method"]:
            raise ValueError(f"Install the tokenizer for {model}")
        return {
            "fixture": fixture,
            "model": model,
            "host": urlsplit(uri).hostname,
            "text": payload,
            "reported_input": total,
            "local_raw": raw["tokens"],
            "generic_raw": generic.text(payload)["tokens"],
            "method": raw["method"],
        }


def audio_records(repo, cache):
    files = (
        [
            f"chat_audio_models_gemini_gemini-2_5-flash_can_understand_{kind}audio"
            for kind in ("", "mp3_")
        ]
        + [
            f"transcription_basic_functionality_{api}_gemini-2_5-flash_can_transcribe_{kind}"
            for api in ("gemini", "vertexai")
            for kind in ("audio", "with_language_hint")
        ]
        + ["providers_gemini_with_the_decisions_api_judges_audio_video_and_a_pdf"]
    )
    rows = []
    with (
        Counter("gemini-2.5-flash", cache=cache) as counter,
        tempfile.TemporaryDirectory() as tmp,
    ):
        for name in files:
            for uri, req, res in records(repo, name):
                if "questions" in req:
                    if req["model"] != "models/gemini-decision-1":
                        raise ValueError(name)
                    if req["input"][0]["type"] != "audio":
                        continue
                    model = "gemini-decision-1"
                    clip = req["input"][0]
                    usage = {
                        r["modality"]: r["tokens"]
                        for r in res["usage"]["input_tokens_by_modality"]
                    }
                    texts = []
                else:
                    model = res["modelVersion"]
                    if (
                        model != "gemini-2.5-flash"
                        or model + ":generateContent" not in uri
                    ):
                        raise ValueError(name)
                    parts = req["contents"][0]["parts"]
                    (clip,) = [
                        p.get("inlineData", p.get("inline_data"))
                        for p in parts
                        if "text" not in p
                    ]
                    texts = [p["text"] for p in parts if "text" in p]
                    usage = {
                        r["modality"].lower(): r["tokenCount"]
                        for r in res["usageMetadata"]["promptTokensDetails"]
                    }
                raw = base64.b64decode(clip["data"], validate=True)
                mime = clip.get("mimeType", clip.get("mime_type"))
                if mime not in ("audio/wav", "audio/mpeg"):
                    raise ValueError(mime)
                original = Path(tmp) / (
                    "original.wav" if mime == "audio/wav" else "original.mp3"
                )
                original.write_bytes(raw)
                decoded = Path(tmp) / "decoded.wav"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(original),
                        "-map",
                        "0:a:0",
                        "-c:a",
                        "pcm_s16le",
                        str(decoded),
                    ],
                    check=True,
                )
                with wave.open(str(decoded), "rb") as wav:
                    frames, hz = wav.getnframes(), wav.getframerate()
                estimate = counter.audio(frames, hz, "input")["tokens"]
                if counter.wav_file(decoded, "input")["tokens"] != estimate or (
                    mime == "audio/wav"
                    and counter.wav_file(original, "input")["tokens"] != estimate
                ):
                    raise ValueError("WAV and sample-frame counts differ")
                rows.append(
                    {
                        "fixture": name,
                        "model": model,
                        "host": urlsplit(uri).hostname,
                        "mime": mime,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "frames": frames,
                        "sample_rate": hz,
                        "reported_audio": usage["audio"],
                        "gemini_developer_32_per_second": estimate,
                        "reported_text": usage["text"],
                        "local_raw_text": sum(counter.text(t)["tokens"] for t in texts)
                        if texts
                        else None,
                    }
                )
    return rows


def shared_audio():
    # Durations are representable at each of the tested sample rates.
    milliseconds = [
        0,
        10,
        40,
        80,
        120,
        500,
        990,
        1000,
        1010,
        1040,
        2000,
        3700,
        4320,
        10000,
        60000,
    ]
    methods = {}
    with tempfile.TemporaryDirectory() as tmp:
        for model in read(ROOT / "data/models.json"):
            rules = model.get("audio", {})
            if not rules:
                continue
            with Counter(model["id"]) as counter:
                for direction, rule in rules.items():
                    caps = model_info(model["id"])["capabilities"]["audio"]
                    hz = caps[direction].get("required_sample_rate", 16000)
                    counts = []
                    qualities = []
                    for ms in milliseconds:
                        frames = ms * hz // 1000
                        path = Path(tmp) / f"{hz}-{ms}.wav"
                        if not path.exists():
                            with wave.open(str(path), "wb") as wav:
                                wav.setparams(
                                    (1, 2, hz, frames, "NONE", "not compressed")
                                )
                                wav.writeframes(bytes(frames * 2))
                        if (
                            (
                                rule in {"whisper_window", "gemma4_unified"}
                                and ms > 30000
                            )
                            or (rule == "cohere_transcribe" and ms > 35000)
                            or (
                                rule == "ming_latents"
                                and direction == "input"
                                and frames == 0
                            )
                            or (rule in {"canary_salm", "canary_v2"} and frames < 320)
                            or (rule in {"kanana_omni", "phi4_multimodal"} and frames < 400)
                            or (
                                rule in {"nemotron_omni", "vibe_voice_asr", "nemotron_asr_streaming", "audio_flamingo3", "audio_flamingo_next"}
                                and frames == 0
                            )
                            or (rule == "parakeet_nemo_v2" and frames <= 256)
                            or (rule == "mimo_audio_patches" and frames <= 480)
                        ):
                            for operation, args in (
                                (counter.audio, (frames, hz, direction)),
                                (counter.wav_file, (path, direction)),
                            ):
                                try:
                                    operation(*args)
                                except ValueError as error:
                                    if "invalid input" not in str(error):
                                        raise
                                else:
                                    raise ValueError(
                                        f"Unexpectedly accepted {ms} ms for {rule}"
                                    )
                            counts.append(None)
                            qualities.append(None)
                            continue
                        count = counter.audio(frames, hz, direction)
                        if count != counter.wav_file(path, direction):
                            raise ValueError(
                                f"Sample and WAVE counts differ for {model['id']}"
                            )
                        counts.append(count["tokens"])
                        qualities.append(count["quality"])
                    observed_qualities = set(qualities) - {None}
                    quality = (
                        next(iter(observed_qualities))
                        if len(observed_qualities) == 1
                        else "mixed"
                    )
                    key = f"{count['method']}/{quality}"
                    entry = methods.setdefault(
                        key, {"counts": counts, "models_by_direction": {}}
                    )
                    if (
                        quality == "mixed"
                        and entry.setdefault("qualities", qualities) != qualities
                    ):
                        raise ValueError(f"Inconsistent quality for {key}")
                    if entry["counts"] != counts:
                        raise ValueError(f"Inconsistent counts for {key}")
                    entry["models_by_direction"].setdefault(direction, []).append(
                        model["id"]
                    )
    return {"durations_ms": milliseconds, "methods": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    shared = []
    for route, model in ROUTES.items():
        control = None
        for case, text in GENERATIONS.items():
            row = prompt_record(
                args.repo,
                f"chat_basic_chat_functionality_{route}_{case}",
                model,
                text,
                args.cache,
            )
            if control is None:
                control = row
            else:
                for key in ("local_raw", "generic_raw"):
                    row[key + "_delta_error"] = (row[key] - control[key]) - (
                        row["reported_input"] - control["reported_input"]
                    )
            shared.append(row)
    counts = []
    for route, model in {
        **ROUTES,
        "gemini_gemini-3_5-flash": "gemini-3.5-flash",
        "hetzner": "glm-5.3-flash",
    }.items():
        if route == "gemini_gemini-2_5-flash":
            continue
        suffix = "counts_a_staged_message"
        if route == "hetzner":
            suffix += "_on_zai-org_glm-5_3-flash"
        elif not route.startswith("vertexai"):
            suffix += "_without_mutating_the_chat"
        counts.append(
            prompt_record(
                args.repo,
                f"chat_count_tokens_with_{route}_{suffix}",
                model,
                CONTROL,
                args.cache,
            )
        )
    report = {
        "source_revision": REV,
        "audio": audio_records(args.repo, args.cache),
        "shared_audio": shared_audio(),
        "shared_single_user_requests": shared,
        "archived_count_endpoints": counts,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
