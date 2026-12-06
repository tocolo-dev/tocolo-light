"""Compare local counts with the English and Chinese WAV examples in Alibaba's HTTP guide."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

from score_hosted_probes import load_source
from score_public_usage import Counter

MODEL = "qwen-audio-3.1-asr-flash"
SOURCES = {
    "en": (
        "https://www.alibabacloud.com/help/en/model-studio/qwen-audio-asr-http-api.md",
        "3a46772f17a059bd42f03ab907d6528cec49153c8eca2150dca371d7a5f78273",
        "7ec0fc354b505bd6486454f1e6f3216fca081cfaa641cf8ae3c38f497d5b7a38",
    ),
    "zh": (
        "https://help.aliyun.com/zh/model-studio/qwen-audio-asr-http-api.md",
        "12cf210a2339a2f4d41d6d0f217ff365365c11e022272be8c141129f7f7b0786",
        "7eab87aa77b70d8905047dbced20cc1b6bacffc4c31b8d3f52bbceeaea79e9c4",
    ),
}


def checked(path, url, digest, fetch):
    data = load_source(path, url, fetch)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed example at {url}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    with Counter(MODEL) as counter:
        for locale, (url, doc_sha, wav_sha) in SOURCES.items():
            doc = checked(
                args.sources / (locale + ".md"), url, doc_sha, args.fetch
            ).decode()
            cases = []
            for block in doc.split("<Tab title="):
                if "--data '" not in block or "```json title=" not in block:
                    continue
                req = json.JSONDecoder().raw_decode(
                    block.split("--data '", 1)[1].lstrip()
                )[0]
                resp = json.JSONDecoder().raw_decode(
                    block.split("```json title=", 1)[1].split("\n", 1)[1].lstrip()
                )[0]
                if req["model"] != MODEL:
                    raise ValueError("Unexpected model")
                parts = [p for msg in req["input"]["messages"] for p in msg["content"]]
                (audio,) = [p for p in parts if p["type"] == "input_audio"]
                wav_url = audio["input_audio"]["data"]
                path = args.sources / (locale + ".wav")
                checked(path, wav_url, wav_sha, args.fetch)
                with wave.open(str(path), "rb") as clip:
                    frames, hz = clip.getnframes(), clip.getframerate()
                estimate = counter.wav_file(path, "input")
                if estimate != counter.audio(frames, hz, "input"):
                    raise ValueError("WAV and duration results disagree")
                has_text = any(p["type"] == "input_text" for p in parts)
                if not has_text and estimate["tokens"] != resp["usage"]["input_tokens"]:
                    raise ValueError("Published audio-only example differs")
                cases.append(
                    {
                        "request_id": resp["request_id"],
                        "with_text_context": has_text,
                        "reported_input": resp["usage"]["input_tokens"],
                        "audio_estimate": estimate["tokens"],
                    }
                )
            if len(cases) != 3 or sum(c["with_text_context"] for c in cases) != 1:
                raise ValueError("Incomplete example set")
            results[locale] = {
                "source": url,
                "wav": wav_url,
                "samples": frames,
                "sample_rate": hz,
                "cases": cases,
            }
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
