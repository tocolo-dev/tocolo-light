"""Replay selected prompt counts and buffered generations from two public VCR suites.

Decode only hash-verified data. Never run archive code or retain prompts, media,
headers or responses in a receipt. See docs/live-verification.md.
"""

import hashlib
import json
from collections import defaultdict
from urllib.parse import urlsplit

from common import require


COMPONENTS = {"text", "framing", "tools", "response_format", "images", "audio", "pdf", "video"}


def body(record):
    # RubyLLM stores bytes or a JSON string. Pydantic AI stores a parsed object.
    data = record["body"]
    if "string" in data:
        raw = data["string"]
        return json.loads(raw), raw.encode() if isinstance(raw, str) else raw
    return data["content"], None


def number(n):
    require(type(n) is int and n >= 0, "invalid recorded token count")
    return n


def gemini(usage, field):
    total = number(usage["promptTokenCount"])
    parts = usage["promptTokensDetails"]
    require(
        not usage.get("cachedContentTokenCount")
        and not usage.get("toolUsePromptTokenCount")
        and total == sum(number(p["tokenCount"]) for p in parts)
        and number(usage["totalTokenCount"])
        == total
        + number(usage.get("candidatesTokenCount", 0))
        + number(usage.get("thoughtsTokenCount", 0)),
        "unreconciled Gemini generation",
    )
    if field == "total":
        return total
    # The selected PDFs are reported as IMAGE, without other images in the body.
    modality = {"audio": "AUDIO", "images": "IMAGE", "pdf": "IMAGE"}[field]
    return sum(p["tokenCount"] for p in parts if p["modality"] == modality)


def openai(route, url, response, field):
    require(url.netloc == "api.openai.com" and field == "total", "OpenAI source")
    if route == "input_tokens":
        require(
            url.path == "/v1/responses/input_tokens"
            and response["object"] == "response.input_tokens",
            "expected preflight",
        )
        return number(response["input_tokens"])
    if route == "chat":
        require(
            url.path == "/v1/chat/completions"
            and response["object"] == "chat.completion",
            "expected Chat Completions",
        )
        prompt, generated = "prompt_tokens", "completion_tokens"
    else:
        require(
            route == "responses"
            and url.path == "/v1/responses"
            and response["object"] == "response"
            and response["status"] == "completed",
            "expected Responses",
        )
        prompt, generated = "input_tokens", "output_tokens"
    usage = response["usage"]
    observed = number(usage[prompt])
    require(
        number(usage["total_tokens"]) == observed + number(usage[generated]),
        "unreconciled OpenAI usage",
    )
    return observed


def compare(counter, pin, sample, interaction):
    req, res = interaction["request"], interaction["response"]
    url = urlsplit(req["uri"])
    data, raw = body(req)
    response, _ = body(res)
    status = res["status"]
    model, route = pin["model"], pin["route"]
    field = sample["field"]
    google = route in {"vertex", "developer"}
    require(
        req["method"].upper() == "POST"
        and url.scheme == "https"
        and (status["code"] if isinstance(status, dict) else status) == 200
        and not data.get("stream")
        and not response.get("error")
        and data.get("model", model if google else None) == model
        and (response.get("model") or response.get("modelVersion"))
        == pin.get("served", model),
        pin["file"],
    )
    if google:
        host = "aiplatform" if route == "vertex" else "generativelanguage"
        version = "v1beta1" if route == "vertex" else "v1beta"
        require(
            url.netloc == host + ".googleapis.com"
            and url.path.startswith(f"/{version}/")
            and url.path.endswith(f"/models/{model}:generateContent"),
            pin["file"],
        )
        observed = gemini(response["usageMetadata"], field)
        local = counter.gemini_request_detailed(data)
    elif route == "messages":
        usage = response["usage"]
        require(
            url.netloc == "api.anthropic.com"
            and url.path == "/v1/messages"
            and field == "total"
            and response["type"] == "message"
            and not usage.get("server_tool_use"),
            pin["file"],
        )
        observed = (
            number(usage["input_tokens"])
            + number(usage.get("cache_creation_input_tokens", 0))
            + number(usage.get("cache_read_input_tokens", 0))
        )
        local = counter.anthropic_messages_detailed(data)
    else:
        observed = openai(route, url, response, field)
        local = (
            counter.chat_detailed(data)
            if route == "chat"
            else counter.openai_responses(data)
        )
    value = local["total"] if field == "total" else local["breakdown"][field]
    return {
        "recording_sha256": pin["sha256"],
        "index": sample["index"],
        "wire_sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
        "model": model,
        "route": route,
        "field": field,
        "quality": local["quality"],
        "observed": observed,
        "local": value,
        "local_total": local["total"],
        "breakdown": local["breakdown"],
        "error": value - observed,
    }


def replay(pool, pin, path):
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("!binary", Loader.construct_yaml_binary)
    with path.open("rb") as source:
        raw = source.read(1_000_001)
    require(
        len(raw) <= 1_000_000 and hashlib.sha256(raw).hexdigest() == pin["sha256"],
        f"recording changed: {path.name}",
    )
    data = yaml.load(raw, Loader=Loader)
    items = data.get("http_interactions", data.get("interactions"))
    with pool.open(pin["model"]) as counter:
        return [
            compare(counter, pin, sample, items[sample["index"]])
            for sample in pin["samples"]
        ]


def check(rows, pins):
    """Validate the same receipt in the offline worker and at release review."""
    for row in rows:
        number(row["index"])
    actual = {(row["recording_sha256"], row["index"]): row for row in rows}
    pairs = defaultdict(list)
    require(len(actual) == len(rows) > 0, "duplicate or missing recorded requests")
    for pin in pins:
        if not pin["file"].startswith("request-"):
            continue
        for sample in pin["samples"]:
            key = (pin["sha256"], sample["index"])
            row = actual.pop(key, None)
            label = f"{pin['file']} interaction {sample['index']}"
            require(row is not None, f"missing {label}")
            observed, local = number(row["observed"]), number(row["local"])
            parts = row.get("breakdown")
            total = number(row.get("local_total"))
            # Losing an overestimated attachment can reduce the absolute error.
            # Check what was counted independently of the provider comparison.
            require(
                isinstance(parts, dict)
                and parts.keys() == COMPONENTS
                and total == sum(number(v) for v in parts.values())
                and sample["requires"]
                and all(parts.get(k, 0) > 0 for k in sample["requires"])
                and local == (total if sample["field"] == "total" else parts[sample["field"]])
                and local > 0,
                f"inconsistent breakdown for {label}",
            )
            require(
                row["model"] == pin["model"]
                and row["route"] == pin["route"]
                and row["field"] == sample["field"]
                and row["quality"] == "estimate"
                and type(row["error"]) is int
                and row["error"] == local - observed
                and observed == number(sample["observed"]) > 0,
                f"inconsistent {label}",
            )
            if "pair" in sample:
                # Matched routes illustrate reporting differences. Neither is
                # a universal target for a counter opened by model ID alone.
                require(row["wire_sha256"] == sample["wire_sha256"], label)
                require(
                    local == number(sample["local_baseline"]),
                    f"model-only local baseline changed for {label}",
                )
                pairs[sample["pair"]].append(row)
            else:
                require(
                    abs(row["error"]) <= number(sample["max_error"]),
                    f"recorded error increased for {label} to {row['error']}",
                )
    require(not actual and pairs, "incomplete recorded request selection")
    for name, pair in pairs.items():
        require(
            len(pair) == 2
            and {r["route"] for r in pair} == {"vertex", "developer"}
            and {r["field"] for r in pair} == {"total"}
            and len({(r["model"], r["wire_sha256"], r["local"]) for r in pair}) == 1
            and pair[0]["observed"] != pair[1]["observed"],
            f"inconsistent Gemini pair: {name}",
        )
