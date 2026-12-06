"""Compare candidate raw text tokenizers against archived Grok and Sonar reply usage."""

import argparse
import hashlib
import json
import re
from collections import Counter as Frequencies
from contextlib import ExitStack
from pathlib import Path

from score_grok_words import MULTI, PAGES
from score_hosted_probes import load_source
from score_live_and_sonar import LLAMA, R1, forum, postman
from score_public_usage import Counter

MODELS = {
    "o200k": "gpt-4o",
    "cl100k": "gpt-4",
    "grok_words": "grok-4.3",
    "grok_unicode": "grok-4.6",
    "h200k": "tinker/thinkingmachines/Inkling-2-Small",
    "llama": LLAMA,
    "r1": R1,
}
GATEWAY = {
    **PAGES,
    "grok-4.5": "0b4d092a0119878c5351086b5b4dccdf3cda688b98b5fb74f5cf44bc676504b6",
    "grok-4.6": "34ab5b99eb98d1f430edab0872072e4538de1908442d183ffbe781cc9b074d84",
    "grok-4.7": "8bf7fe473fae023e0f604aa0db56e3988ffbb24980042eb4538b7a2911f04271",
}
HF = "https://huggingface.co/datasets/AgentNativeResearchLab/tbs-grok4.6-trajectories"
REV = "49b8c0768c1e7655dfb51855f8a2c4883c6fe7b9"
SESSIONS = (
    "w1/clinical-metadata-recovery__XDKKXXL",
    "w2/navigation-sensor-calibration__8hpfotU",
)


def gateway(args, model):
    url = f"https://developers.cloudflare.com/ai/models/xai/{model}/index.md"
    data = load_source(args.sources / f"xai--{model}.md", url, args.fetch)
    if hashlib.sha256(data).hexdigest() != GATEWAY[model]:
        raise ValueError(f"Changed gateway examples for {model}")
    seen = set()
    for code in re.findall(
        r"^```json[^\n]*\n(.*?)^```", data.decode(), re.MULTILINE | re.DOTALL
    ):
        try:
            res = json.loads(code)
        except json.JSONDecodeError:
            continue  # Some published previews truncate JSON at 8000 characters.
        if (
            not isinstance(res, dict)
            or res.get("model") != model
            or not res.get("usage")
        ):
            continue
        u = res["usage"]
        if model == MULTI:
            out = res.get("output", [])
            if (
                res["status"] != "completed"
                or len(out) != 1
                or out[0]["type"] != "message"
                or u.get("num_server_side_tools_used")
            ):
                continue
            (part,) = out[0]["content"]
            if (
                part["type"] != "output_text"
                or u["total_tokens"] != u["input_tokens"] + u["output_tokens"]
            ):
                raise ValueError("Unexpected Responses accounting")
            text = part["text"]
            total = u["output_tokens"] - u["output_tokens_details"]["reasoning_tokens"]
        else:
            (choice,) = res["choices"]
            text = choice["message"].get("content")
            if (
                choice["finish_reason"] not in ("stop", "length")
                or not text
                or choice["message"].get("tool_calls")
            ):
                continue
            total = u["completion_tokens"]
            if (
                u["total_tokens"]
                != u["prompt_tokens"]
                + total
                + u["completion_tokens_details"]["reasoning_tokens"]
            ):
                raise ValueError("Unexpected Chat Completions accounting")
        if res["id"] in seen:
            raise ValueError("Repeated gateway response")
        seen.add(res["id"])
        yield url, res["id"], text, total


def cli_final(args, run):
    def records(filename):
        url = f"{HF}/resolve/{REV}/{run}/agent/grok-session/{filename}.jsonl"
        path = args.sources / (run.split("/")[0] + "-" + filename + ".jsonl")
        return [
            json.loads(line) for line in load_source(path, url, args.fetch).splitlines()
        ]

    (start,) = [e for e in records("events") if e["type"] == "turn_started"]
    if start["model_id"] != "grok-4.6":
        raise ValueError("Unexpected CLI model selection")
    sid = start["session_id"]
    usages = {}
    for e in records("unified-log"):
        if e.get("sid") == sid and e["msg"] == "shell.turn.inference_done":
            loop = e["ctx"]["loop_index"]
            if usages.setdefault(loop, e) != e:
                raise ValueError("Conflicting duplicate inference event")
    messages = [m for m in records("chat_history") if m["type"] == "assistant"]
    if sorted(usages) != list(range(1, len(messages) + 1)):
        raise ValueError("Missing CLI inference records")
    last = messages[-1]
    if (
        last["model_id"] != "grok-4.6-build"
        or last.get("tool_calls")
        or not last.get("content")
    ):
        raise ValueError("Expected a tool-free final assistant message")
    u = usages[len(messages)]["ctx"]
    return (
        f"{HF}/tree/{REV}/{run}",
        sid,
        last["content"],
        u["completion_tokens"] - u["reasoning_tokens"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rows = {model: list(gateway(args, model)) for model in GATEWAY}
    rows["grok-4.6-build (CLI)"] = [cli_final(args, run) for run in SESSIONS]
    sonar = []
    for source, _, res in [forum(args, 3555, 1), postman(args)]:
        (choice,) = res["choices"]
        if choice["finish_reason"] != "stop":
            raise ValueError("Expected a completed Sonar reply")
        sonar.append(
            (
                source,
                res["id"],
                choice["message"]["content"],
                res["usage"]["completion_tokens"],
            )
        )
    rows["sonar-reasoning-pro"] = sonar
    report = {"candidate_models": MODELS, "routes": {}}
    with ExitStack() as stack:
        counters = {
            key: stack.enter_context(Counter(model, cache=args.cache))
            for key, model in MODELS.items()
        }
        for counter in counters.values():
            if "missing_asset" in counter.text("")["method"]:
                raise ValueError("Install the pinned candidate tokenizers")
        for route, examples in rows.items():
            cases = []
            errors = Frequencies()
            for source, response, text, reported in examples:
                predictions = {
                    key: c.text(text)["tokens"] for key, c in counters.items()
                }
                errors.update(
                    {key: abs(n - reported) for key, n in predictions.items()}
                )
                cases.append(
                    {
                        "source": source,
                        "record_id": response,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "reported": reported,
                        "candidate_tokens": predictions,
                    }
                )
            report["routes"][route] = {"cases": cases, "absolute_error_sum": errors}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
