"""Replay pinned ReqLLM HTTP fixtures without contacting model providers."""

import argparse
import base64
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path

from compare_proxies import ROOT, Counter, read

REV = "d1acc6d278ac2fe20ab01dc9226efdc5513f0d3f"
PREFIX = "test/support/fixtures/"
SOURCE = f"https://github.com/agentjido/req_llm/tree/{REV}/{PREFIX}"
# Each entry names the archived folder, the response model and a candidate.
ROUTES = {
    "google/gemini_pro_latest": ("gemini-3.1-pro-preview", "gemini-3.1-pro-preview"),
    "google/gemini_3_pro_image": ("gemini-3-pro-image", "gemini-3-pro-preview"),
    "google/gemini_3_pro_image_preview": (
        "gemini-3-pro-image-preview",
        "gemini-3-pro-preview",
    ),
    "zai/glm_4_5_flash": ("glm-4.5-flash", "zai-org/GLM-4.5"),
    "zai_coder/glm_4_5_flash": ("glm-4.5-flash", "zai-org/GLM-4.5"),
    "xai/grok_4_20_0309_non_reasoning": ("grok-4.20-0309-non-reasoning", None),
    "xai/grok_4_20_0309_reasoning": ("grok-4.20-0309-reasoning", None),
    "xai/grok_4_3": ("grok-4.3", None),
    "openrouter/x_ai_grok_4_20_multi_agent": (
        "x-ai/grok-4.20-multi-agent-20260309",
        None,
    ),
    "openrouter/amazon_nova_2_lite_v1": ("amazon/nova-2-lite-v1", None),
    "openrouter/perplexity_sonar_reasoning_pro": (
        "perplexity/sonar-reasoning-pro",
        "deepseek-ai/DeepSeek-R1",
    ),
    "zenmux/qwen_qwen3_vl_plus": ("qwen/qwen3-vl-plus", "qwen3-vl-30b-a3b"),
}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def measurements(request, body):
    if any(
        k in request
        for k in ("tools", "response_format", "tool_choice", "systemInstruction")
    ):
        return None
    if "contents" in request:
        parts = [p for msg in request["contents"] for p in msg["parts"]]
        if any(set(p) != {"text"} for p in parts):
            return None
        usage = body["usageMetadata"]
        total = usage["promptTokenCount"]
        if usage["promptTokensDetails"] != [{"modality": "TEXT", "tokenCount": total}]:
            raise ValueError("Expected text-only prompt usage")
        return [p["text"] for p in parts], total, {}
    messages = request.get("messages", [])
    if not messages or any(
        m["role"] not in ("assistant", "system", "user")
        or not isinstance(m.get("content"), str)
        or set(m) - {"role", "content"}
        for m in messages
    ):
        return None
    choice = body["choices"][0]
    usage = body["usage"]
    extra = {}
    if body["model"] == "glm-4.5-flash":
        extra = {
            "finish": choice["finish_reason"],
            "output_reported": usage["completion_tokens"],
            "reasoning_reported": usage.get("completion_tokens_details", {}).get(
                "reasoning_tokens"
            ),
        }
        for field in ("content", "reasoning_content"):
            extra[field] = choice["message"].get(field) or ""
    return [m["content"] for m in messages], usage["prompt_tokens"], extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    pins = read(ROOT / "data/artifacts.json")
    catalog = {m["id"]: m for m in read(ROOT / "data/models.json")}
    rows = []
    with ExitStack() as stack:
        counters = {}
        for folder, (model, candidate) in ROUTES.items():
            for name in ("gpt-4o", candidate):
                if name and name not in counters:
                    counter = stack.enter_context(Counter(name, cache=args.cache))
                    if name != "gpt-4o":
                        pin = pins[catalog[name]["artifact"]]
                        if pin["sha256"] not in counter.text("")["method"]:
                            raise ValueError(f"Missing candidate asset for {name}")
                    counters[name] = counter
            names = (
                git(args.repo, "ls-tree", "-r", "--name-only", REV, PREFIX + folder)
                .decode()
                .splitlines()
            )
            if not names:
                raise ValueError(f"No archived fixtures in {folder}")
            for path in names:
                if not path.endswith(".json"):
                    continue
                fixture = json.loads(git(args.repo, "show", f"{REV}:{path}"))
                response = fixture["response"]
                body = response.get("body")
                if response["status"] != 200 or not isinstance(body, dict):
                    continue
                request = json.loads(
                    base64.b64decode(fixture["request"]["body"]["b64"], validate=True)
                )
                sample = measurements(request, body)
                if sample is None:
                    continue
                if body.get("modelVersion", body.get("model")) != model:
                    raise ValueError(f"Unexpected response model for {path}")
                texts, observed, extra = sample
                record = {
                    "path": path.removeprefix(PREFIX),
                    "date": response["headers"]["date"][0],
                    "requested": request.get("model")
                    or fixture["request"]["url"].split("/models/")[1].split(":")[0],
                    "resolved": model,
                    "message_count": len(texts),
                    "input_reported": observed,
                }
                output = {
                    k: extra.pop(k)
                    for k in ("content", "reasoning_content")
                    if k in extra
                }
                record.update(extra)
                for name in filter(None, ("gpt-4o", candidate)):
                    counter = counters[name]
                    record[name] = {
                        "input_raw": sum(counter.text(t)["tokens"] for t in texts)
                    }
                    record[name].update(
                        {
                            k + "_raw": counter.text(t)["tokens"]
                            for k, t in output.items()
                        }
                    )
                rows.append(record)
    args.output.write_text(
        json.dumps({"source": SOURCE, "records": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
