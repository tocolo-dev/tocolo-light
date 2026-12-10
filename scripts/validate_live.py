#!/usr/bin/env python3
"""Opt-in live token-count drift validation against free provider count endpoints or OpenRouter.

Safe by default: runs in --dry-run mode unless --execute is explicitly passed, estimates exact
input cost locally via Lexcount beforehand, and enforces a hard --budget-usd cap.

Examples:
  # 1. Free Anthropic official /v1/messages/count_tokens check ($0.00 cost)
  ANTHROPIC_API_KEY=... PYTHONPATH=bindings/python python3 scripts/validate_live.py \
      --provider anthropic --models claude-sonnet-4-6,claude-haiku-4-5-20251001 --execute

  # 2. Free Google Gemini official countTokens check ($0.00 cost)
  GEMINI_API_KEY=... PYTHONPATH=bindings/python python3 scripts/validate_live.py \
      --provider gemini --models gemini-2.5-pro,gemini-2.5-flash --cache /path/to/cache --execute

  # 3. Budget-capped OpenRouter max_tokens=1 probe (dry-run first to inspect projected cost!)
  PYTHONPATH=bindings/python python3 scripts/validate_live.py \
      --provider openrouter --models openai/gpt-4o,deepseek/deepseek-chat=deepseek-ai/DeepSeek-V3 --budget-usd 0.05
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from decimal import Decimal
from pathlib import Path

from lexcount import Counter, model_info


_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_ERROR_PREVIEW_BYTES = 4096
_MAX_API_KEY_BYTES = 8192


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Enforce HTTPS-only redirects and strip auth headers across host changes."""

    max_redirections = 5

    if not hasattr(urllib.request.HTTPRedirectHandler, "http_error_308"):
        http_error_308 = urllib.request.HTTPRedirectHandler.http_error_307

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_parsed = urllib.parse.urlparse(req.full_url)
            new_parsed = urllib.parse.urlparse(new_req.full_url)
            if new_parsed.scheme.lower() != "https":
                raise urllib.error.URLError(
                    f"refusing non-HTTPS redirect to {new_parsed.scheme or 'unknown'} scheme"
                )
            if old_parsed.netloc.lower() != new_parsed.netloc.lower():
                strip = {"authorization", "x-api-key", "x-goog-api-key"}
                for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                    for k in [k for k in hdr_map if k.lower() in strip]:
                        del hdr_map[k]
        return new_req

DEFAULT_PROBES = [
    {
        "name": "single_user_english",
        "messages": [{"role": "user", "content": "Explain binary search in one short sentence."}],
    },
    {
        "name": "system_plus_multiturn",
        "system": "You are terse and precise.",
        "messages": [
            {"role": "user", "content": "What is 2 + 2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "Multiply that by 3."},
        ],
    },
    {
        "name": "unicode_and_code",
        "messages": [
            {
                "role": "user",
                "content": "Summarize: fn add(a: i32, b: i32) -> i32 { a + b } // Café 南山 🧪",
            }
        ],
    },
    {
        "name": "single_tool_schema",
        "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "units": {"type": "string", "enum": ["c", "f"]},
                    },
                    "required": ["city"],
                },
            }
        ],
    },
]


def _require_api_key(env_name: str) -> str:
    key = os.environ.get(env_name)
    if not key:
        raise RuntimeError(f"{env_name} is required")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in key):
        raise RuntimeError(f"{env_name} must not contain control characters")
    if len(key.encode("utf-8")) > _MAX_API_KEY_BYTES:
        raise RuntimeError(f"{env_name} exceeds {_MAX_API_KEY_BYTES} bytes")
    return key


def http_json(url: str, payload: dict, headers: dict) -> dict:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS URL: {url}")
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers})
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(req, timeout=30) as resp:
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise RuntimeError(f"response from {url.split('?', 1)[0]} exceeded {_MAX_RESPONSE_BYTES} bytes")
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        safe_url = url.split("?", 1)[0]
        detail = e.read(_MAX_ERROR_PREVIEW_BYTES).decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {e.code} from {safe_url}: {detail}") from e


def to_openai_chat(probe: dict, model: str) -> dict:
    msgs = []
    if "system" in probe:
        msgs.append({"role": "system", "content": probe["system"]})
    msgs.extend(probe["messages"])
    req = {"model": model, "messages": msgs}
    if "tools" in probe:
        req["tools"] = [{"type": "function", "function": t} for t in probe["tools"]]
    return req


def to_anthropic_payload(probe: dict, model: str) -> dict:
    req = {"model": model, "messages": probe["messages"]}
    if "system" in probe:
        req["system"] = probe["system"]
    if "tools" in probe:
        req["tools"] = [
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "input_schema": t["parameters"],
            }
            for t in probe["tools"]
        ]
    return req


def _uppercase_gemini_schema(schema: dict) -> dict:
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = v.upper()
        elif isinstance(v, dict):
            out[k] = _uppercase_gemini_schema(v)
        elif isinstance(v, list):
            out[k] = [_uppercase_gemini_schema(item) if isinstance(item, dict) else item for item in v]
        else:
            out[k] = v
    return out


def to_gemini_payload(probe: dict) -> dict:
    contents = []
    for m in probe["messages"]:
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    req = {"contents": contents}
    if "system" in probe:
        req["systemInstruction"] = {"parts": [{"text": probe["system"]}]}
    if "tools" in probe:
        decls = []
        for t in probe["tools"]:
            decl = dict(t)
            if isinstance(decl.get("parameters"), dict):
                decl["parameters"] = _uppercase_gemini_schema(decl["parameters"])
            decls.append(decl)
        req["tools"] = [{"functionDeclarations": decls}]
    return req


def estimate_local(counter: Counter, provider: str, model: str, probe: dict) -> dict:
    if provider == "anthropic":
        res = counter.anthropic_messages_detailed(to_anthropic_payload(probe, model))
        return {"tokens": res["total"], "quality": res["quality"], "method": res["method"]}
    if provider == "gemini":
        res = counter.gemini_request_detailed(to_gemini_payload(probe))
        return {"tokens": res["total"], "quality": res["quality"], "method": res["method"]}
    res = counter.chat_detailed(to_openai_chat(probe, model))
    return {"tokens": res["total"], "quality": res["quality"], "method": res["method"]}


def call_live(provider: str, model: str, probe: dict) -> int:
    if provider == "anthropic":
        key = _require_api_key("ANTHROPIC_API_KEY")
        resp = http_json(
            "https://api.anthropic.com/v1/messages/count_tokens",
            to_anthropic_payload(probe, model),
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        return int(resp["input_tokens"])

    if provider == "gemini":
        key = _require_api_key("GEMINI_API_KEY")
        gemini_model = model.removeprefix("google/").removeprefix("models/")
        encoded_model = urllib.parse.quote(gemini_model, safe="")
        resp = http_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{encoded_model}:countTokens",
            to_gemini_payload(probe),
            {"x-goog-api-key": key},
        )
        return int(resp["totalTokens"])

    key = _require_api_key("OPENROUTER_API_KEY")
    payload = to_openai_chat(probe, model)
    payload["max_tokens"] = 1
    payload["temperature"] = 0
    resp = http_json(
        "https://openrouter.ai/api/v1/chat/completions",
        payload,
        {"Authorization": f"Bearer {key}", "X-Title": "lexcount-live-validation"},
    )
    usage = resp.get("usage") or {}
    if "prompt_tokens" not in usage:
        raise RuntimeError(f"OpenRouter response missing usage.prompt_tokens: {resp}")
    return int(usage["prompt_tokens"])


def open_counter(model_id: str, cache: str | None) -> tuple[str, str, Counter]:
    """Open a local Lexcount Counter, supporting `api_model=local_model` overrides and
    gateway-prefixed OpenRouter slugs (e.g., `openai/gpt-4o` -> `gpt-4o`)."""
    if "=" in model_id:
        api_id, local_id = model_id.split("=", 1)
        return api_id, local_id, Counter(local_id, cache=cache)
    try:
        model_info(model_id)
        return model_id, model_id, Counter(model_id, cache=cache)
    except ValueError as err:
        if "/" in model_id and "unknown model" in str(err).lower():
            local_id = model_id.split("/", 1)[1]
            return model_id, local_id, Counter(local_id, cache=cache)
        raise


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["anthropic", "gemini", "openrouter"], required=True)
    ap.add_argument("--models", required=True, help="Comma-separated model IDs (optional api_id=lexcount_id)")
    ap.add_argument("--cache", default=None, help="Optional Lexcount tokenizer cache directory")
    ap.add_argument("--budget-usd", type=Decimal, default=Decimal("0.25"), help="Hard projected USD cap")
    ap.add_argument("--execute", action="store_true", help="Actually send network requests (default: dry-run)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()
    if not args.budget_usd.is_finite() or args.budget_usd < 0:
        ap.error("--budget-usd must be a non-negative finite decimal")

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        ap.error("--models must contain at least one model ID")
    plan = []
    projected_usd = Decimal("0")

    for spec in model_ids:
        api_model, local_model, counter = open_counter(spec, args.cache)
        with counter:
            for probe in DEFAULT_PROBES:
                local = estimate_local(counter, args.provider, local_model, probe)
                est_usd = Decimal("0")
                if args.provider == "openrouter":
                    try:
                        c = counter.cost({"input": local["tokens"], "output": 1})
                        est_usd = Decimal(c["total_usd"])
                    except ValueError:
                        est_usd = Decimal("0.001")  # conservative fallback if unpriced
                projected_usd += est_usd
                plan.append({"model": api_model, "probe": probe, "local": local, "est_usd": est_usd})

    print(f"Provider: {args.provider} | Probes: {len(plan)} | Projected cost: ${projected_usd:.6f} (cap: ${args.budget_usd})")
    if projected_usd > args.budget_usd:
        print(f"ABORTED: projected cost ${projected_usd:.6f} exceeds --budget-usd ${args.budget_usd}", file=sys.stderr)
        return 2

    if not args.execute:
        print("Dry-run only (pass --execute to send live requests):")
        for item in plan:
            print(
                f"  {item['model']:36} {item['probe']['name']:24} local={item['local']['tokens']:4d} "
                f"({item['local']['quality']}) est=${item['est_usd']:.6f}"
            )
        return 0

    results = []
    print(f"{'Model':36} {'Probe':24} {'Local':>7} {'Live':>7} {'Diff':>7}")
    print("-" * 86)
    try:
        for item in plan:
            live_tokens = call_live(args.provider, item["model"], item["probe"])
            diff = item["local"]["tokens"] - live_tokens
            print(
                f"{item['model']:36} {item['probe']['name']:24} {item['local']['tokens']:7d} {live_tokens:7d} {diff:+7d}"
            )
            results.append(
                {
                    "model": item["model"],
                    "probe": item["probe"]["name"],
                    "local_tokens": item["local"]["tokens"],
                    "live_tokens": live_tokens,
                    "diff": diff,
                    "quality": item["local"]["quality"],
                    "method": item["local"]["method"],
                }
            )
    finally:
        if args.out and results:
            args.out.write_text(
                json.dumps({"provider": args.provider, "results": results}, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"Saved report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
