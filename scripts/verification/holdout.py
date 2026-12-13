"""Replay public request recordings without contacting providers."""

import base64
import gzip
import hashlib
import json
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import live_router
import recorded_requests
from common import (
    FIXTURES,
    ROOT,
    check_usage_replay,
    embedding_processor_pins,
    outcome,
    read,
    require,
    sha,
)
from direct_inputs import INTERLEAVED as INTERLEAVED_BETA


def holdout_regressions(rows, baseline, recordings):
    """The original signed errors preserve history. All six inputs now match."""
    expected = {
        digest: (pin["file"], pin["url"], count)
        for pin in recordings
        if pin["file"].startswith("anthropic-test_")
        for digest, count in pin.get("input_tokens_by_request", {}).items()
    }
    require(
        len(rows) == len(expected) > 0
        and {r["request_sha256"] for r in rows} == expected.keys() == baseline.keys(),
        "incomplete Messages replay",
    )
    for row in rows:
        observed = row.get("input_tokens")
        local, error = row.get("local_tokens"), row.get("error")
        source = row.get("file"), row.get("source"), observed
        require(
            type(observed) is type(local) is type(error) is int
            and observed > 0
            and local >= 0
            and error == local - observed
            and source == expected[row["request_sha256"]],
            "inconsistent Messages replay",
        )
    return [r["request_sha256"] for r in rows if r["error"]]


def replay(cache, refs):
    import yaml
    from tocolo import Counter

    rows = []
    seen = set()
    recordings = read(ROOT / "verification/references.json")
    for source in recordings:
        if not source["file"].startswith("anthropic-test_"):
            continue
        path = refs / source["file"]
        require(sha(path) == source["sha256"], f"recording changed: {path.name}")
        for index, interaction in enumerate(
            yaml.safe_load(path.read_bytes())["interactions"]
        ):
            if not interaction["request"]["uri"].endswith("/v1/messages"):
                continue
            request = json.loads(interaction["request"]["body"])
            # Preserve the original complete request. Duplicate streamed/async cassettes
            # with the same input are a single statistical unit within a model.
            key = hashlib.sha256(
                json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            raw = interaction["response"]["body"]["string"]
            if isinstance(raw, bytes):
                raw = (gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw).decode()
            if raw.lstrip().startswith("{"):
                message = json.loads(raw)
            else:
                events = [
                    json.loads(line[5:].strip())
                    for line in raw.splitlines()
                    if line.startswith("data:")
                ]
                message = next(
                    e["message"] for e in events if e.get("type") == "message_start"
                )
            usage = message["usage"]
            require(
                not usage.get("cache_read_input_tokens")
                and not usage.get("cache_creation_input_tokens"),
                "holdout contains cached usage requiring separate accounting",
            )
            require(
                all(
                    isinstance(m["content"], str)
                    or all(block["type"] == "text" for block in m["content"])
                    for m in request["messages"]
                ),
                "holdout contains non-text input",
            )
            with Counter(request["model"], cache=str(cache)) as c:
                count = c.anthropic_messages(request)
            require(count["quality"] == "estimate", "unexpected hosted fidelity")
            ref = usage["input_tokens"]
            rows.append(
                {
                    "file": source["file"],
                    "index": index,
                    "source": source["url"],
                    "request_sha256": key,
                    "response_id": message["id"],
                    "route": request["model"],
                    "observed_model": message["model"],
                    "turns": len(request["messages"]),
                    "class": "prefill"
                    if request["messages"][-1]["role"] == "assistant"
                    else (
                        "conversation"
                        if len(request["messages"]) > 1
                        else "single user"
                    ),
                    "input_tokens": ref,
                    "local_tokens": count["tokens"],
                    "error": count["tokens"] - ref,
                }
            )
    baseline = read(FIXTURES / "contracts/holdout-baseline.json")
    review = holdout_regressions(rows, baseline, recordings)
    return {
        "status": "review" if review else "passed",
        "regressions": review,
        "records": rows,
        "scope": "originally source-held-out, now regression evidence after prefill review",
        "source_revision": "30d4d939c4b48b45115c2c1a95332d1d0688277c",
    }


def bedrock_text(path):
    from urllib.parse import unquote

    import yaml

    (interaction,) = yaml.safe_load(path.read_bytes())["interactions"]
    request = interaction["request"]
    model = unquote(request["uri"].split("/model/")[1].split("/")[0]).removeprefix(
        "us."
    )
    body = json.loads(request["body"])
    response = json.loads(interaction["response"]["body"]["string"])
    usage = response["usage"]
    require(
        model.startswith("amazon.nova-")
        and usage["totalTokens"] == usage["inputTokens"] + usage["outputTokens"],
        path.name,
    )
    # A text-only first user turn can be compared to the entire request.
    # Include inputs even if output generation hit its cap.
    if not body.get("system") and not body.get("toolConfig"):
        (message,) = body["messages"]
        (part,) = message["content"]
        require(message["role"] == "user" and set(part) == {"text"}, path.name)
        yield model, "single_input", part["text"], usage["inputTokens"]
    # Only completed, unredacted replies. Provider totals may include
    # delimiters missing from the visible completion.
    if response["stopReason"] == "end_turn":
        (part,) = response["output"]["message"]["content"]
        require(set(part) == {"text"}, path.name)
        yield model, "reply", part["text"], usage["outputTokens"]


def request_body(recording):
    """Check captured bytes against the ReqLLM fixture's separate JSON field."""
    # ReqLLM's test/support/fixture.ex stores both forms. Our SHA-256 pins
    # authenticate the fixture bytes, not the publisher's account or invoice.
    request = recording["request"]
    wire = base64.b64decode(request["body"]["b64"], validate=True)
    body = json.loads(wire)
    require(
        request["method"].upper() == "POST"
        and recording["response"]["status"] == 200
        and not recording.get("streaming")
        and not body.get("stream")
        and body == request["canonical_json"],
        "inconsistent recorded request",
    )
    return body, hashlib.sha256(wire).hexdigest()


def wire_request(recording, endpoint):
    body, digest = request_body(recording)
    provider = recording["provider"]
    require(
        provider in ("openrouter", "zenmux")
        and recording["request"]["url"] == f"https://{provider}.ai/api/v1/{endpoint}"
        and recording["model_spec"] == f"{provider}:{body['model']}",
        "inconsistent gateway route",
    )
    return body, digest


def interleaved_header(headers):
    """Recognize one measured flag in a ReqLLM header list. Never copy headers."""
    return any(
        flag.strip() == INTERLEAVED_BETA
        for name, values in headers.items()
        if name.lower() == "anthropic-beta" and isinstance(values, list)
        for value in values
        if isinstance(value, str)
        for flag in value.split(",")
    )


def direct_input(pin, item, pool):
    """Compare uncached native API requests, preserving provider-specific fields."""
    request, wire = request_body(item)
    metadata = {}
    provider, model = item["model_spec"].split(":", 1)
    response = item["response"]
    body = response["body"]
    headers = response["headers"]
    when = parsedate_to_datetime(headers["date"][0])
    url = urlsplit(item["request"]["url"])
    served = body.get("model") or body.get("modelVersion")
    require(
        provider == item["provider"]
        and request.get("model", model) == model
        and served == pin["served"]
        and url.scheme == "https"
        and "server" in headers
        and body.get("error") is None,
        pin["file"],
    )
    with pool.open(model) as counter:
        if provider == "google":
            endpoint = "generateContent"
            usage = body["usageMetadata"]
            n = usage["promptTokenCount"]
            require(
                url.netloc == "generativelanguage.googleapis.com"
                and url.path == f"/v1beta/models/{model}:generateContent"
                and body["responseId"]
                and "server-timing" in headers
                and not usage.get("cachedContentTokenCount")
                and not usage.get("toolUsePromptTokenCount")
                and usage["totalTokenCount"]
                == n
                + usage.get("candidatesTokenCount", 0)
                + usage.get("thoughtsTokenCount", 0),
                pin["file"],
            )
            count = counter.gemini_request_detailed(request)
        elif provider == "anthropic":
            endpoint = "messages"
            usage = body["usage"]
            n = usage["input_tokens"]
            require(
                url.netloc == "api.anthropic.com"
                and url.path == "/v1/messages"
                and "request-id" in headers
                and body["type"] == "message"
                and not usage.get("cache_creation_input_tokens")
                and not usage.get("cache_read_input_tokens")
                and not usage.get("server_tool_use"),
                pin["file"],
            )
            count = counter.anthropic_messages_detailed(request)
            if interleaved_header(item["request"].get("headers", {})):
                require(
                    "betas" not in request and "anthropic_beta" not in request,
                    pin["file"],
                )
                # Keep the original wire digest and the result from the body
                # alone so a replay can distinguish code and metadata changes.
                metadata["body_only_local"] = count["total"]
                metadata["interleaved_beta"] = True
                count = counter.anthropic_messages_detailed(
                    {**request, "betas": [INTERLEAVED_BETA]}
                )
        else:
            require(
                provider == "openai"
                and url.netloc == "api.openai.com"
                and "x-request-id" in headers,
                pin["file"],
            )
            usage = body["usage"]
            if url.path == "/v1/embeddings":
                endpoint = "embeddings"
                n = usage["prompt_tokens"]
                texts = (
                    request["input"]
                    if isinstance(request["input"], list)
                    else [request["input"]]
                )
                require(
                    texts
                    and all(isinstance(text, str) for text in texts)
                    and n == usage["total_tokens"]
                    and len(texts) == len(body["data"])
                    and all(
                        row["index"] == i and row["embedding"]
                        for i, row in enumerate(body["data"])
                    ),
                    pin["file"],
                )
                total = sum(counter.text_batch(texts))
                quality = counter.text(texts[0])["quality"]
                count = {"total": total, "quality": quality}
            else:
                endpoint = "responses"
                n = usage["input_tokens"]
                require(
                    url.path == "/v1/responses"
                    and usage["total_tokens"] == n + usage["output_tokens"]
                    and not usage["input_tokens_details"]["cached_tokens"]
                    and body["status"] in ("completed", "incomplete")
                    and abs(body["created_at"] - when.timestamp()) <= 40,
                    pin["file"],
                )
                count = counter.openai_responses(request)
    require(type(n) is int and n > 0, pin["file"])
    return {
        "source": pin["url"],
        "recording_sha256": pin["sha256"],
        "wire_sha256": wire,
        "date": when.date().isoformat(),
        "endpoint": endpoint,
        "provider": provider,
        "model": model,
        "served": served,
        "local_quality": count["quality"],
        "observed": n,
        "local": count["total"],
        "error": count["total"] - n,
        **metadata,
    }


def processed_length(checkpoints, model, text, raw):
    """Independent checkpoint diagnostic, never a provider billing correction."""
    from tokenizers import Tokenizer

    if model not in checkpoints:
        return None
    artifact, expected = checkpoints[model]
    data = artifact.read_bytes()
    require(
        len(data) == expected["bytes"]
        and hashlib.sha256(data).hexdigest() == expected["sha256"],
        f"unverified embedding tokenizer for {model}",
    )
    engine = Tokenizer.from_str(data.decode("utf-8"))
    engine.no_padding()
    engine.no_truncation()
    require(len(engine.encode(text, add_special_tokens=False).ids) == raw, model)
    return len(engine.encode(text, add_special_tokens=True).ids)


def router_input(pin, recording, pool, checkpoints):
    """Score historical requests independently of current routes or prices."""
    from tocolo import model_info

    endpoint = (
        live_router.EMBED
        if pin["file"].endswith(("-embed_basic.json", "/embed_basic.json"))
        else live_router.CHAT
    )
    request, wire_sha = wire_request(recording, endpoint)
    require(recording["provider"] == "openrouter", pin["file"])
    route = request["model"]
    response = recording["response"]
    usage = live_router.observation(
        response["body"], route, pin.get("canonical", route), endpoint
    )
    require("upstream" in usage and "cost_usd" in usage, pin["file"])
    model = pin.get("local_model") or model_info("openrouter/" + route)["id"]
    with pool.open(model) as counter:
        text = None
        if endpoint == live_router.EMBED:
            text = request["input"]
            require(
                isinstance(text, str) and request["encoding_format"] == "float",
                pin["file"],
            )
            part = {"type": "text", "text": text}
            local = counter.count_request(
                {"messages": [{"role": "user", "content": [part]}]}
            )
        else:
            local = counter.chat_detailed(dict(request, model=model))
            messages = request["messages"]
            if (
                len(messages) == 1
                and messages[0]["role"] == "user"
                and not request.get("tools")
                and not request.get("response_format")
            ):
                text = messages[0]["content"]
        raw = counter.text_tokens(text) if isinstance(text, str) else None
    date = parsedate_to_datetime(response["headers"]["date"][0])
    return {
        "source": pin["url"],
        "recording_sha256": pin["sha256"],
        "wire_sha256": wire_sha,
        "date": date.date().isoformat(),
        "raw": raw,
        "processed": processed_length(checkpoints, model, text, raw)
        if endpoint == live_router.EMBED
        else None,
        "route": route,
        "endpoint": endpoint,
        "model": model,
        "upstream": usage["upstream"],
        "served": usage["served"],
        "local_quality": local["quality"],
        "observed": usage["live_tokens"],
        "local": local["total"],
        "error": local["total"] - usage["live_tokens"],
    }


def gateway_text(path):
    recording = read(path)
    response = recording["response"]["body"]
    (choice,) = response["choices"]
    require(
        choice["finish_reason"] == "stop" and not choice["message"].get("tool_calls"),
        path.name,
    )
    request, _ = wire_request(recording, live_router.CHAT)
    route = request["model"]
    model = {"x-ai/grok-4.3": "grok-4.3", "amazon/nova-pro-v1": "amazon.nova-pro-v1:0"}[
        route
    ]
    require(response["model"] in {route, route + "-20260430"}, path.name)
    usage = response["usage"]
    reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
    # In these recordings OpenRouter includes reasoning in completion.
    # ZenMux reports it separately. Prove the split from each total.
    visible = usage["completion_tokens"]
    if recording["provider"] == "openrouter":
        visible -= reasoning
        # Parse the real receipt through the same code as opt-in live
        # validation. Preserve all request fields apart from the route alias.
        receipt = live_router.observation(
            response, route, route + "-20260430", live_router.CHAT
        )
        yield model, "routed_input", dict(request, model=model), receipt["live_tokens"]
    else:
        require(recording["provider"] == "zenmux", path.name)
    require(
        visible > 0
        and usage["total_tokens"] == usage["prompt_tokens"] + reasoning + visible,
        path.name,
    )
    yield model, "reply", choice["message"]["content"], visible


def embedding_checkpoints(cache):
    return {
        name: (cache / pin["sha256"], pin)
        for name, pin in embedding_processor_pins().items()
    }


def replay_usage(cache, refs):
    from tocolo import CounterPool

    records = []
    inputs = []
    direct = []
    requests = []
    checkpoints = embedding_checkpoints(cache)
    seen = set()
    references = read(ROOT / "verification/references.json")
    with CounterPool(str(cache)) as pool:
        for pin in references:
            if pin["file"].startswith("request-"):
                requests.extend(recorded_requests.replay(pool, pin, refs / pin["file"]))
                continue
            if not pin["file"].startswith(("usage-", "router-", "direct-")):
                continue
            path = refs / pin["file"]
            require(sha(path) == pin["sha256"], f"recording changed: {path.name}")
            if pin["file"].startswith("direct-"):
                direct.append(direct_input(pin, read(path), pool))
                continue
            if pin["file"].startswith("router-"):
                inputs.append(router_input(pin, read(path), pool, checkpoints))
                continue
            extract = bedrock_text if path.suffix == ".yaml" else gateway_text
            for model, kind, text, observed in extract(path):
                key = (model, kind, json.dumps(text, sort_keys=True))
                require(
                    key not in seen and text,
                    f"duplicate or empty observation: {path.name}",
                )
                seen.add(key)
                with pool.open(model) as c:
                    local = c.chat(text) if kind == "routed_input" else c.text(text)
                require(local["quality"] == "estimate", model)
                records.append(
                    dict(
                        model=model,
                        kind=kind,
                        source=pin["url"],
                        observed=observed,
                        local=local["tokens"],
                        error=local["tokens"] - observed,
                    )
                )
    rows = {
        "records": records,
        "router_inputs": inputs,
        "direct_inputs": direct,
        "complex_inputs": requests,
    }
    # Preserve all signed differences even if this lane is the only one run.
    return {**rows, **outcome(lambda: check_usage_replay(rows, references))}
