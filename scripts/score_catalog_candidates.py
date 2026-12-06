"""Screen the installed generative tokenizer catalog on archived Grok and Sonar text."""

import argparse
import base64
import hashlib
import json
from pathlib import Path

from compare_proxies import ROOT, Counter, read
from score_grok_words import MULTI
from score_live_and_sonar import PRO, forum, postman
from score_reasoning_routes import sonar_receipts
from score_remaining_candidates import gateway
from score_sdk_recordings import PREFIX, REV, git


def reqllm(repo, provider, route, served):
    filename = f"{PREFIX}{provider}/{route}/basic.json"
    source = f"https://github.com/agentjido/req_llm/blob/{REV}/{filename}"
    record = json.loads(git(repo, "show", f"{REV}:{filename}"))
    request = json.loads(
        base64.b64decode(record["request"]["body"]["b64"], validate=True)
    )
    response = record["response"]["body"]
    usage = response["usage"]
    (choice,) = response["choices"]
    if (
        request != record["request"]["canonical_json"]
        or record["model_spec"] != f"{provider}:{request['model']}"
        or response["model"] != served
        or choice["finish_reason"] != "stop"
        or choice["message"].get("tool_calls")
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise ValueError(f"Unexpected ReqLLM record {route}")
    reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
    return (
        source,
        [m["content"] for m in request["messages"]],
        usage["prompt_tokens"],
        choice["message"]["content"],
        usage["completion_tokens"] - reasoning,
    )


def cases(args):
    for _, receipt, text, n in gateway(args, MULTI):
        yield (
            MULTI,
            "gateway/" + receipt,
            [text],
            n,
            "output",
            f"https://developers.cloudflare.com/ai/models/xai/{MULTI}/index.md",
        )
    for source, _, fields, usage, reply in sonar_receipts(args, (148, 312)):
        yield (
            PRO,
            source.split("/")[-1],
            fields,
            usage["prompt_tokens"],
            "input",
            source,
        )
        yield (
            PRO,
            source.split("/")[-1],
            [reply],
            usage["completion_tokens"],
            "output",
            source,
        )
    for source, fields, response in (forum(args, 3555, 1), postman(args)):
        usage = response["usage"]
        (choice,) = response["choices"]
        if (
            choice["finish_reason"] != "stop"
            or usage["total_tokens"]
            != usage["prompt_tokens"] + usage["completion_tokens"]
        ):
            raise ValueError("Inconsistent Sonar response")
        if fields:
            yield PRO, response["id"], fields, usage["prompt_tokens"], "input", source
        yield (
            PRO,
            response["id"],
            [choice["message"]["content"]],
            usage["completion_tokens"],
            "output",
            source,
        )
    for model, provider, folder, served in (
        (
            PRO,
            "openrouter",
            "perplexity_sonar_reasoning_pro",
            "perplexity/sonar-reasoning-pro",
        ),
        (
            MULTI,
            "openrouter",
            "x_ai_grok_4_20_multi_agent",
            "x-ai/grok-4.20-multi-agent-20260309",
        ),
        (MULTI, "venice", "grok_4_20_multi_agent", "grok-4-20-multi-agent"),
    ):
        source, fields, prompt, reply, output = reqllm(
            args.repo, provider, folder, served
        )
        receipt = "reqllm" if provider == "openrouter" else "reqllm-venice"
        yield model, receipt, fields, prompt, "input", source
        yield model, receipt, [reply], output, "output", source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "repo", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pins = read(ROOT / "data/artifacts.json")
    registry = read(ROOT / "data/models.json")
    candidates = {}
    for model in registry:
        if model["backend"] == "artifact" and model["task"] in {
            "reasoning",
            "generation",
        }:
            pin = pins[model["artifact"]]
            candidates.setdefault(pin["sha256"], model["id"])
    for model in (
        "gpt-4",
        "gpt-4o",
        "grok-4.3",
        "grok-4.7",
        "gemini-4-argon",
        "tinker/thinkingmachines/Inkling-2-Small",
    ):
        candidates[model] = model

    rows = list(cases(args))
    report = {
        "cases": [
            {
                "model": model,
                "receipt": receipt,
                "unit": unit,
                "reported": n,
                "source": source,
                "field_sha256": [
                    hashlib.sha256(t.encode()).hexdigest() for t in fields
                ],
            }
            for model, receipt, fields, n, unit, source in rows
        ],
        "predictions": {},
    }
    for model in candidates.values():
        with Counter(model, cache=args.cache) as counter:
            method = counter.text("")["method"]
            if "missing_asset" in method:
                raise ValueError(f"Install the tokenizer for {model}")
            report["predictions"][model] = {
                "method": method,
                "counts_in_case_order": [
                    sum(counter.text(t)["tokens"] for t in fields)
                    for _, _, fields, _, _, _ in rows
                ],
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
