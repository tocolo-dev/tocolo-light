"""Compare local text and audio counts to pinned Braintrust Google SDK recordings."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import tempfile
import wave
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import yaml
from score_embedding_media import BRAINTRUST
from score_public_usage import Counter
from score_responses import blob

PREFIX = "py/src/braintrust/integrations/google_genai/cassettes"
MODELS = {"gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-4-argon"}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    files = subprocess.check_output(
        ["git", "-C", args.repo, "ls-tree", "-r", "--name-only", BRAINTRUST, PREFIX],
        text=True,
    ).splitlines()
    replies = defaultdict(dict)
    audio = []
    continuation = []
    with ExitStack() as stack:
        counters = {
            m: stack.enter_context(Counter(m, cache=args.cache))
            for m in sorted(MODELS | {"gpt-4o", "gemini-2.5-pro"})
        }
        for c in counters.values():
            if "missing_asset" in c.text("")["method"]:
                raise ValueError("Required tokenizer is missing")
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for path in sorted(files):
            if not path.endswith(".yaml"):
                continue
            cassette = yaml.safe_load(blob(args.repo, BRAINTRUST, path))
            for index, row in enumerate(cassette.get("interactions", [])):
                request = row["request"]
                if (
                    ":generateContent" not in request["uri"]
                    or row["response"]["status"]["code"] != 200
                ):
                    continue
                model = request["uri"].split("/models/")[-1].split(":")[0]
                if model not in MODELS:
                    continue
                res = json.loads(row["response"]["body"]["string"])
                if res.get("modelVersion") != model:
                    continue
                req = json.loads(request["body"])
                usage = res["usageMetadata"]
                loc = f"{path}#{index}"
                if path.endswith("/test_audio_input_usage.yaml"):
                    (inline,) = [
                        part["inlineData"]
                        for msg in req["contents"]
                        for part in msg["parts"]
                        if "inlineData" in part
                    ]
                    raw = base64.urlsafe_b64decode(inline["data"])
                    wav = folder / "sample.wav"
                    wav.write_bytes(raw)
                    (observed,) = [
                        p["tokenCount"]
                        for p in usage["promptTokensDetails"]
                        if p["modality"] == "AUDIO"
                    ]
                    with wave.open(io.BytesIO(raw)) as header:
                        frames = header.getnframes()
                        rate = header.getframerate()
                    audio.append(
                        {
                            "fixture": loc,
                            "response_id": res["responseId"],
                            "model": model,
                            "wav_sha256": hashlib.sha256(raw).hexdigest(),
                            "sample_frames": frames,
                            "sample_rate": rate,
                            "comparable": frames > 0,
                            "observed_audio": observed,
                            "local_audio": counters[model].wav_file(wav, "input")[
                                "tokens"
                            ],
                        }
                    )
                cand = res.get("candidates", [])
                if len(cand) != 1:
                    continue
                parts = cand[0].get("content", {}).get("parts", [])
                if (
                    len(parts) != 1
                    or "text" not in parts[0]
                    or parts[0].get("thought")
                    or set(parts[0]) - {"text", "thoughtSignature"}
                ):
                    continue
                observed = usage.get("candidatesTokenCount")
                if type(observed) is not int or observed <= 0:
                    continue
                visible = parts[0]["text"]
                values = {
                    "model": counters[model].text(visible)["tokens"],
                    "generic": counters["gpt-4o"].text(visible)["tokens"],
                }
                if model == "gemini-4-argon":
                    values["previous_gemma3"] = counters["gemini-2.5-pro"].text(
                        visible
                    )["tokens"]
                    (msg,) = req["contents"]
                    (part,) = msg["parts"]
                    continuation.append(
                        {
                            "fixture": loc,
                            "continuation": "continuationToken" in req,
                            "prompt_sha256": digest(part["text"]),
                            "raw_text_tokens": counters[model].text(part["text"])[
                                "tokens"
                            ],
                            "reported_prompt": usage["promptTokenCount"],
                            "observed_visible": observed,
                            "reported_thoughts": usage.get("thoughtsTokenCount", 0),
                        }
                    )
                # A streaming fixture or another SDK version can reuse an identical
                # response. Score each distinct string/observed-count pair once.
                key = f"{digest(visible)}/{observed}"
                sample = replies[model].setdefault(
                    key,
                    {
                        "observed_visible": observed,
                        "characters": len(visible),
                        "local": values,
                        "sources": [],
                    },
                )
                sample["sources"].append(
                    {
                        "fixture": loc,
                        "response_id": res.get("responseId"),
                        "finish": cand[0].get("finishReason"),
                        "grounding_metadata": bool(cand[0].get("groundingMetadata")),
                    }
                )
    summary = {}
    for model, samples in replies.items():
        summary[model] = {
            "distinct_text_and_count_pairs": len(samples),
            "nonstream_records": sum(len(s["sources"]) for s in samples.values()),
            "candidates": {},
        }
        for name in next(iter(samples.values()))["local"]:
            errors = [
                abs(s["local"][name] - s["observed_visible"]) for s in samples.values()
            ]
            summary[model]["candidates"][name] = {
                "exact": errors.count(0),
                "absolute_error_sum": sum(errors),
                "largest_error": max(errors),
                "reported_tokens": sum(s["observed_visible"] for s in samples.values()),
            }
    if set(replies) != MODELS or len(continuation) != 2 or len(audio) != 3:
        raise ValueError("Unexpected archive coverage")
    report = {
        "revision": BRAINTRUST,
        "summary": summary,
        "argon_continuation": continuation,
        "audio": audio,
        "visible_replies": replies,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
