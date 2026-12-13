"""Plan, run or replay synthetic usage probes. See docs/live-verification.md."""

import argparse
import hashlib
import http.client
import json
import os
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter as Tally
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path

if __package__:
    from .verification import accuracy, direct_inputs
    from .verification import live_router as router
else:
    from verification import accuracy, direct_inputs
    from verification import live_router as router

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "target/live"
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_API_KEY_BYTES = 8192
KEYS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


FailedRequest = router.FailedRequest


def encode_body(value):
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def http_json(url, payload=None, headers=None):
    """Never forward credentials, store bodies, echo remote errors, or retry."""
    body = encode_body(payload) if payload is not None else None
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", **(headers or {})}
    )
    if req.type != "https":
        raise ValueError("HTTPS required")
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(req, timeout=30) as resp:
            raw = resp.read(_MAX_RESPONSE_BYTES + 1)
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise FailedRequest("oversize")
        return json.loads(raw, parse_float=Decimal)
    except urllib.error.HTTPError as e:
        e.close()
        raise FailedRequest(e.code) from None
    except (OSError, http.client.HTTPException, ValueError, InvalidOperation, RecursionError):
        # BadStatusLine can include remote text. Keep transport failures
        # opaque even on malformed or truncated responses.
        raise FailedRequest("transport or decoding") from None


def write(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            json.dump(report, stream, default=str, indent=2)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def catalog_snapshot(refresh, path=None, *, weekly=False):
    lists = router.WEEKLY if weekly else router.LISTS
    if path is None:
        path = LIVE / ("openrouter-weekly.json" if weekly else "openrouter.json")
    if refresh:
        snapshot = {
            kind: http_json(f"{router.API}/{url}") for kind, url in lists.items()
        }
        if weekly:
            snapshot["sort"] = "top-weekly"
        snapshot["fetched_at"] = now()
        write(path, snapshot)
    if not path.is_file():
        raise ValueError("pass --refresh once to fetch the public OpenRouter catalogs")
    data = json.loads(path.read_bytes(), parse_float=Decimal)
    if weekly and data.get("sort") != "top-weekly":
        raise ValueError("refresh the weekly rankings before selecting by rank")
    return data


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, default=str).encode()
    ).hexdigest()


DEFAULT_PROBES = [
    {
        "name": "single_user_english",
        "messages": [
            {"role": "user", "content": "Explain binary search in one short sentence."}
        ],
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
    if not key.isascii() or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in key):
        raise RuntimeError(f"{env_name} must not contain control characters")
    if len(key.encode("utf-8")) > _MAX_API_KEY_BYTES:
        raise RuntimeError(f"{env_name} exceeds {_MAX_API_KEY_BYTES} bytes")
    return key


def check_text_probe(probe, target):
    # A dropped control would disappear from both the estimate and the wire
    # hash. Require a deliberate mapping before extending these fixed probes.
    if (
        probe.keys() - {"name", "messages", "system", "tools"}
        or ("system" in probe and not isinstance(probe["system"], str))
        or not probe.get("messages")
        or any(
            message.keys() != {"role", "content"}
            or message["role"] not in ("user", "assistant")
            or not isinstance(message["content"], str)
            for message in probe["messages"]
        )
        or any(
            tool.keys() - {"name", "description", "parameters"}
            for tool in probe.get("tools", ())
        )
    ):
        raise ValueError(f"unmapped {target} probe field")


def to_openai_chat(probe: dict, model: str) -> dict:
    check_text_probe(probe, "Chat")
    msgs = []
    if "system" in probe:
        msgs.append({"role": "system", "content": probe["system"]})
    msgs.extend(probe["messages"])
    req = {"model": model, "messages": msgs}
    if "tools" in probe:
        req["tools"] = [{"type": "function", "function": t} for t in probe["tools"]]
    return req


def to_openai_responses(probe, model):
    check_text_probe(probe, "Responses")
    req = {"model": model, "input": probe["messages"]}
    if "system" in probe:
        req["instructions"] = probe["system"]
    if "tools" in probe:
        req["tools"] = [{"type": "function", **tool} for tool in probe["tools"]]
    return req


def to_anthropic_payload(probe: dict, model: str) -> dict:
    check_text_probe(probe, "Anthropic")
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
            out[k] = [
                _uppercase_gemini_schema(item) if isinstance(item, dict) else item
                for item in v
            ]
        else:
            out[k] = v
    return out


def to_gemini_payload(probe: dict) -> dict:
    check_text_probe(probe, "Gemini")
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


EXTENDED = [
    {
        "name": "multilingual_whitespace",
        "messages": [
            {
                "role": "user",
                "content": "  가나다한글 と かな\t汉字\r\nCafé Cafe\u0301\u200b 🙂 👩🏽‍💻\n"
                "مرحبا بالعالم  हिन्दी  ไทย  Ελληνικά  \n\n" * 3,
            }
        ],
    },
    {
        "name": "json_lines",
        "messages": [
            {
                "role": "user",
                "content": "\n".join(
                    json.dumps(
                        {"i": i, "ok": bool(i % 2), "v": i * 31, "s": f"a_{i}"},
                        separators=(",", ":"),
                    )
                    for i in range(16)
                ),
            }
        ],
    },
]

# The first probe anchors two contrasts, changing only normalization or spacing.
_KO_TEXT = "KTX 표 구하기가 하늘의 별 따기네요."
KOREAN = [
    {"name": name, "messages": [{"role": "user", "content": text}]}
    for name, text in (
        ("korean_nfc", _KO_TEXT),
        ("korean_nfd", unicodedata.normalize("NFD", _KO_TEXT)),
        ("korean_compact", _KO_TEXT.replace(" ", "")),
        (
            "korean_chat",
            "GET /orders가 자꾸 429를 반환해요 ㅠㅠ Retry-After는 초 단위인가요?",
        ),
    )
]
PROBES = {p["name"]: p for p in DEFAULT_PROBES + EXTENDED + KOREAN}
PROBES.update(direct_inputs.PROBES)
SUITES = {
    **direct_inputs.SUITES,
    "smoke": ("single_user_english", "unicode_and_code"),
    "full": tuple(p["name"] for p in DEFAULT_PROBES),
    "extended": tuple(p["name"] for p in DEFAULT_PROBES + EXTENDED),
    "korean": tuple(p["name"] for p in KOREAN),
}


def plain_text(probe):
    return (
        "native" not in probe
        and len(probe["messages"]) == 1
        and probe["messages"][0]["role"] == "user"
        and "system" not in probe
        and "tools" not in probe
    )


def payload(provider, model, probe, endpoint):
    if "native" in probe:
        if endpoint != "count":
            raise ValueError("native probes require a direct count endpoint")
        return direct_inputs.request(provider, model, probe)
    if provider == "openai":
        return to_openai_responses(probe, model)
    if provider == "anthropic":
        return to_anthropic_payload(probe, model)
    if provider == "gemini":
        return to_gemini_payload(probe)
    if endpoint == router.EMBED:
        check_text_probe(probe, "embedding")
        if not plain_text(probe):
            raise ValueError("embedding probes require one plain user input")
        return {"model": model, "input": probe["messages"][0]["content"]}
    return to_openai_chat(probe, model)


def count_body(provider, model, body):
    if provider == "anthropic" and "betas" in body:
        if body["betas"] != [direct_inputs.INTERLEAVED]:
            raise ValueError("unexpected count header")
        return {k: v for k, v in body.items() if k != "betas"}
    if provider == "gemini":
        return {"generateContentRequest": {"model": "models/" + model, **body}}
    return body


def request_bodies(provider, route, probe):
    """Build the provider input and HTTP body together, including for plan review."""
    body = payload(provider, route.remote, probe, route.endpoint)
    if provider == "openrouter":
        return body, route.body(body)
    return body, count_body(provider, route.remote, body)


def estimate(counter, provider, local, probe, endpoint):
    request = payload(provider, local, probe, endpoint)
    if provider == "openai":
        result = counter.openai_responses(request)
    elif provider == "anthropic":
        result = counter.anthropic_messages_detailed(request)
    elif provider == "gemini":
        result = counter.gemini_request_detailed(request)
    elif endpoint == router.EMBED:
        result = counter.count_request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": request["input"]}],
                    }
                ]
            }
        )
    else:
        result = counter.chat_detailed(request)
    record = {
        "local_tokens": result["total"],
        "quality": result["quality"],
        "method": result["method"],
        "local_warnings": result.get("warnings", []),
    }
    if plain_text(probe):
        raw = counter.text(probe["messages"][0]["content"])
        record.update(raw_tokens=raw["tokens"], raw_quality=raw["quality"])
    return record


def specs_from(text):
    specs = {}
    for spec in text.split(","):
        remote, eq, local = spec.strip().partition("=")
        if not remote or remote in specs or (eq and not local) or "=" in local:
            raise ValueError(
                "expected unique comma-separated model IDs or remote=local pairs"
            )
        specs[remote] = local
    return specs


def direct_routes(provider, specs, lookup):
    seen = set()
    for remote, local in specs.items():
        if provider == "gemini":
            remote = remote.removeprefix("google/").removeprefix("models/")
        else:
            remote = remote.removeprefix(f"{provider}/")
        if not remote or "/" in remote or remote in seen:
            raise ValueError("invalid or duplicate provider model")
        seen.add(remote)
        info = lookup(local or remote)
        if info["id"] != (local or remote):
            raise ValueError(
                "use remote=local with a canonical local model ID for aliases"
            )
        if info["provider"] != ("google" if provider == "gemini" else provider):
            raise ValueError(f"wrong provider for {remote}")
        if info["task"] not in ("reasoning", "generation"):
            raise ValueError(f"expected a generation model for {remote}")
        limits = info.get("limits") or {}
        yield router.Route(
            remote,
            info["id"],
            "count",
            "explicit" if local else "direct",
            True,
            (Decimal(0),) * 3,
            remote,
            context_window=limits.get("context_window"),
            max_input_tokens=limits.get("max_input_tokens"),
        )


def require_local_id(name, lookup):
    # A removed snapshot can still resolve to its base model. Never relabel
    # a count produced by that fallback as a measurement of the old release.
    try:
        if lookup(name)["id"] == name:
            return
    except ValueError:
        pass
    raise ValueError(
        f"install a Tocolo wheel that includes the exact local model ID {name}"
    )


def group(route, provider, suite, cache, counter_cls):
    items = []
    with counter_cls(route.local, cache=cache) as counter:
        for name in SUITES[suite]:
            probe = PROBES[name]
            if route.endpoint == router.EMBED and not plain_text(probe):
                continue
            if "tools" in probe and not route.tools:
                continue
            local = estimate(counter, provider, route.local, probe, route.endpoint)
            # Store a price-independent fingerprint of the provider input for
            # later replays, and one of the full HTTP body for plan review.
            body, wire = request_bodies(provider, route, probe)
            encoded = encode_body(body)
            if not route.fits(local):
                continue
            quote = route.quote(local["local_tokens"], len(encoded))
            items.append(
                {
                    "model": route.remote,
                    "canonical": route.canonical,
                    "local_model": route.local,
                    "match": route.match,
                    "endpoint": route.endpoint,
                    "probe": name,
                    **({"betas": body["betas"]} if "betas" in body else {}),
                    "probe_sha256": hashlib.sha256(encoded).hexdigest(),
                    "request_sha256": hashlib.sha256(encode_body(wire)).hexdigest(),
                    **local,
                    **quote,
                }
            )
    return items


def sums(rows):
    return {
        "requests": len(rows),
        "reserved_tokens": sum(row["reserved_tokens"] for row in rows),
        **{
            k: str(sum((Decimal(row[k]) for row in rows), Decimal(0)))
            for k in ("projected_usd", "reserved_usd")
        },
    }


def plan(args, counter_cls, lookup, pool_cls=None):
    if args.suite in direct_inputs.SUITES:
        direct_inputs.check(args.provider, args.suite)
    auto = args.models == "auto"
    specs = None if auto else specs_from(args.models)
    report = {
        "schema": 1,
        "provider": args.provider,
        "started_at": now(),
        "suite": args.suite,
        "budget_usd": str(args.budget_usd),
        "budget_tokens": args.budget_tokens,
        "status": "plan",
        "results": [],
    }
    skipped = {}
    ranks = {}
    if args.provider == "openrouter":
        catalog = {
            row["id"]: row
            for row in json.loads((ROOT / "data/models.json").read_bytes())
        }
        weekly = bool(args.top_text or args.top_embeddings)
        snapshot = catalog_snapshot(args.refresh or args.execute, weekly=weekly)
        subset = snapshot
        if weekly:
            # Cut before matching or applying a budget. Never backfill a miss
            # with a lower-ranked route or count a skipped alias as a test.
            subset = {}
            for endpoint, count in (
                (router.CHAT, args.top_text),
                (router.EMBED, args.top_embeddings),
            ):
                entries = snapshot[endpoint]["data"][:count]
                subset[endpoint] = {"data": entries}
                ranks.update((r["id"], i) for i, r in enumerate(entries, 1))
            report["weekly_rankings"] = {
                endpoint: [r["id"] for r in subset[endpoint]["data"]]
                for endpoint in subset
            }
        routes, skipped = router.discover(
            subset, catalog, lookup, specs, include_free=args.include_free
        )
        report.update(
            catalog_fetched_at=snapshot["fetched_at"],
            catalog_sha256=digest(snapshot),
            local_catalog_size=len(catalog),
            mapped_routes=len(routes),
            mapped_local_ids=len({route.local for route in routes}),
        )
    else:
        routes = list(direct_routes(args.provider, specs, lookup))
    required = set(
        SUITES["smoke" if args.suite in ("full", "extended") else args.suite]
    )

    def prepare(route, factory):
        if auto and int(digest(route.remote), 16) % args.shards != args.shard - 1:
            return None, "another shard"
        require_local_id(route.local, lookup)
        try:
            rows = group(route, args.provider, args.suite, args.cache, factory)
        except ValueError as exc:
            if not auto:
                raise
            if str(exc).startswith("unsupported:"):
                return None, "unsupported locally"
            # Only a missing installation is skippable. A checksum mismatch
            # or malformed tokenizer must still fail the plan.
            if str(exc).startswith("invalid tokenizer artifact: install the "):
                return None, "local tokenizer required"
            raise
        if not required.issubset(row["probe"] for row in rows):
            if auto:
                return None, "context limit"
            raise ValueError(
                f"{route.remote} context is too small for the required probes"
            )
        return rows, None

    if args.provider == "openrouter" and args.cache and pool_cls and len(routes) > 1:
        # Reuse the verified engine for one file at a time. The pool checks
        # format and splitting options, and each route keeps its own counter.
        pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
        batches = {}
        for route in routes:
            artifact = catalog[route.local].get("artifact")
            key = pins.get(artifact, {}).get("sha256")
            batches.setdefault(key, []).append(route)
        prepared = {}
        with pool_cls(args.cache) as pool:

            def pooled(name, *, cache):
                return pool.open(name)

            for batch in batches.values():
                for route in batch:
                    prepared[route.remote] = prepare(route, pooled)
                pool.clear()
    else:
        prepared = {route.remote: prepare(route, counter_cls) for route in routes}

    # Preserve discovery order for rank ties, budgets and diagnostics.
    candidates = []
    for route in routes:
        rows, exclusion = prepared[route.remote]
        if exclusion:
            skipped[route.remote] = exclusion
            continue
        if ranks:
            for row in rows:
                row["weekly_rank"] = ranks[route.remote]
        candidates.append((route, rows, sums(rows)))
    if ranks:
        # Alternate endpoints at equal rank when both lists were requested.
        candidates.sort(key=lambda entry: ranks[entry[0].remote])
    elif auto:
        # Prefer one recent route per provider and endpoint before filling
        # remaining slots with inexpensive probes. Preserve whole pairs.
        seen = set()

        def priority(entry):
            route, _, costs = entry
            key = (route.remote.split("/")[0], route.endpoint)
            duplicate = key in seen
            seen.add(key)
            return duplicate, Decimal(costs["reserved_usd"])

        candidates.sort(key=priority)
    budget = args.budget_usd
    tokens = args.budget_tokens
    rows = []
    for route, probes, costs in candidates:
        reserve = Decimal(costs["reserved_usd"])
        token_reserve = costs["reserved_tokens"]
        if reserve > budget or token_reserve > tokens:
            if not auto:
                raise ValueError("full plan exceeds --budget-usd or --budget-tokens")
            skipped[route.remote] = "budget"
            continue
        budget -= reserve
        tokens -= token_reserve
        rows.extend(probes)
    if not rows:
        raise ValueError("no probes fit this selection and budget")
    by_local = {}
    for row in rows:
        by_local.setdefault(row["local_model"], set()).add(row["model"])
    report.update(
        plan=rows,
        skipped=skipped,
        totals=sums(rows),
        selected_routes=len({row["model"] for row in rows}),
        selected_local_ids=len(by_local),
        shared_local_ids={
            local: sorted(names) for local, names in by_local.items() if len(names) > 1
        },
    )
    report["plan_sha256"] = plan_digest(report)
    return report, {r.remote: r for r in routes}


def plan_digest(report):
    # A new fetch time or unrelated listing must not invalidate an unchanged
    # plan. Include full wire request digests, quotes, ordering and both caps.
    fields = (
        "schema",
        "provider",
        "suite",
        "budget_usd",
        "budget_tokens",
        "plan",
        "totals",
    )
    return digest({key: report[key] for key in fields})


def match_plan(path, current):
    reviewed = json.loads(path.read_bytes())
    if (
        reviewed.get("status") != "plan"
        or reviewed.get("plan_sha256") != plan_digest(reviewed)
        or reviewed["plan_sha256"] != current["plan_sha256"]
    ):
        raise ValueError("plan changed; review a new dry run before execution")


def call(provider, route, probe, key):
    model = route.remote
    body, wire = request_bodies(provider, route, probe)
    if provider == "openai":
        response = http_json(
            "https://api.openai.com/v1/responses/input_tokens",
            wire,
            {"Authorization": f"Bearer {key}"},
        )
        if (
            not isinstance(response, dict)
            or response.get("object") != "response.input_tokens"
        ):
            raise FailedRequest("unexpected input count response")
        field = "input_tokens"
    elif provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        if body.get("betas"):
            headers["anthropic-beta"] = direct_inputs.INTERLEAVED
        response = http_json(
            "https://api.anthropic.com/v1/messages/count_tokens", wire, headers
        )
        field = "input_tokens"
    elif provider == "gemini":
        slug = urllib.parse.quote(model, safe="")
        response = http_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{slug}:countTokens",
            wire,
            {"x-goog-api-key": key},
        )
        field = "totalTokens"
    else:
        response = http_json(
            f"{router.API}/{route.endpoint}",
            wire,
            {"Authorization": f"Bearer {key}"},
        )
        return router.observation(response, model, route.canonical, route.endpoint)

    if not isinstance(response, dict) or "error" in response:
        raise FailedRequest("provider error")
    # Direct count endpoints do not report the served revision.
    result = {
        "live_tokens": router.tokens(response.get(field)),
        "upstream": provider,
        "served": model,
    }
    if provider == "gemini":
        # Keep numeric evidence of how the preflight classified a PDF.
        # Unknown or partial details must never override the reported total.
        details = response.get("promptTokensDetails")
        if isinstance(details, list) and details:
            counts = {}
            for item in details:
                if not isinstance(item, dict):
                    break
                kind, n = item.get("modality"), item.get("tokenCount")
                if kind not in MODALITIES or type(n) is not int or n < 0:
                    break
                counts[kind] = counts.get(kind, 0) + n
            else:
                if sum(counts.values()) == result["live_tokens"]:
                    result["modalities"] = counts
    return result


MODALITIES = ("TEXT", "IMAGE", "AUDIO", "VIDEO", "DOCUMENT")


def score(rows):
    """Compare like-for-like request totals and raw-text deltas separately."""
    pairs = {}
    counts = []
    deltas = []
    by_endpoint = {}
    for row in rows:
        for field in ("anchor", "raw_delta_error", "diff"):
            row.pop(field, None)
        if "live_tokens" not in row or "error" in row:
            continue
        diff = row["local_tokens"] - row["live_tokens"]
        row["diff"] = diff
        pair = (row["local_tokens"], row["live_tokens"])
        counts.append((row["quality"], *pair))
        by_endpoint.setdefault(row["endpoint"], []).append(pair)
        if "raw_tokens" not in row or not router.known_upstream(row.get("upstream")):
            continue
        key = (
            row["model"],
            row["local_model"],
            row["served"],
            row["upstream"],
            row["endpoint"],
        )
        anchor = pairs.setdefault(key, row)
        if anchor is not row:
            delta = (row["raw_tokens"] - anchor["raw_tokens"]) - (
                row["live_tokens"] - anchor["live_tokens"]
            )
            row.update(anchor=anchor["probe"], raw_delta_error=delta)
            deltas.append(delta)

    return {
        "requests": accuracy.agreement(
            (local, observed) for _, local, observed in counts
        ),
        "by_endpoint": {
            name: accuracy.agreement(values) for name, values in by_endpoint.items()
        },
        **accuracy.breakdown(counts),
        "raw_deltas": accuracy.differences(deltas),
        "failed": len(rows) - len(counts),
    }


def execute(report, routes, out):
    journal = out.with_name(out.name + ".pending")
    if out.exists() or journal.exists():
        raise ValueError("use a new output path for each live run")
    provider = report["provider"]
    key = _require_api_key(KEYS[provider])
    budget = Decimal(report["budget_usd"])
    if provider == "openrouter":
        info = http_json(
            f"{router.API}/key", headers={"Authorization": f"Bearer {key}"}
        )
        router.check_limit(
            info["data"], budget, Decimal(report["totals"]["reserved_usd"])
        )
    # Journal only the new observation. Rewriting a growing 1,000-probe
    # receipt after every request would write over a gigabyte.
    out.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("x", encoding="utf-8") as stream:
        report["status"] = "running"
        # Claim the path exclusively even if another run finished while
        # this one was recomputing prices or checking the credit limit.
        with out.open("x", encoding="utf-8") as initial:
            json.dump(report, initial, default=str)
        try:
            run_probes(report, routes, key, stream)
        finally:
            report["summary"] = score(report["results"])
            report.update(cost_summary(report))
            if report["status"] == "running":
                report["status"] = "stopped"
            write(out, report)
            stream.close()
            journal.unlink()


def check_observation(row):
    """The fixed probes all have nonempty input. Output and price may be zero."""
    prompt = router.tokens(row["live_tokens"])
    if not prompt:
        raise FailedRequest("missing input usage")
    if row["endpoint"] == router.CHAT and (
        "completion_tokens" not in row or "cost_usd" not in row
    ):
        raise FailedRequest("incomplete chat usage")
    output = router.tokens(row.get("completion_tokens", 0))
    if (
        router.money(row.get("cost_usd", 0)) > Decimal(row["reserved_usd"])
        or prompt + output > row["reserved_tokens"]
        or output > row["output_limit"]
    ):
        raise FailedRequest("reservation exceeded")


def cost_summary(report):
    """Reconcile attempted calls, including charges for unusable responses."""
    if report["provider"] != "openrouter":
        return {}
    rows = report["results"]
    charged = unconfirmed = Decimal(0)
    missing = 0
    for row in rows:
        if "cost_usd" in row:
            charged += router.money(row["cost_usd"])
        else:
            missing += 1
            unconfirmed += router.money(row["reserved_usd"])
    costs = {
        "reported_cost_usd": str(charged) if missing < len(rows) else None,
        "missing_cost_receipts": missing,
        "unconfirmed_reserve_usd": str(unconfirmed),
    }
    # Old receipts and interrupted journals can lack these totals.
    for field, expected in costs.items():
        actual = report.get(field, expected)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"inconsistent OpenRouter {field}")
    return costs


def run_probes(report, routes, key, stream):
    provider = report["provider"]
    for row in report["plan"]:
        route = routes[row["model"]]
        record = {**row, "observed_at": now()}
        # A request may be billed even if the process dies before its reply.
        # Mark it first so replay never labels an in-flight call unattempted.
        stream.write(json.dumps({"pending": len(report["results"])}) + "\n")
        stream.flush()
        report["results"].append(record)
        try:
            result = call(provider, route, PROBES[row["probe"]], key)
            record.update(result)
            check_observation(record)
        except (FailedRequest, ValueError, TypeError, AttributeError, KeyError) as exc:
            code = exc.code if isinstance(exc, FailedRequest) else "invalid response"
            if isinstance(exc, FailedRequest) and exc.cost_usd is not None:
                record["cost_usd"] = exc.cost_usd
            record["error"] = code
            # Unsupported variants must not block the rest of a survey.
            # Stop immediately on ambiguous billing, rate, auth or transport failures.
            if code not in (400, 404, 422):
                report["status"] = "stopped"
                raise FailedRequest(code) from None
        finally:
            if "error" not in record and "live_tokens" not in record:
                record["error"] = "interrupted"
            stream.write(json.dumps(record) + "\n")
            stream.flush()
    report["status"] = (
        "partial" if any("error" in r for r in report["results"]) else "complete"
    )


def read_receipt(path):
    report = json.loads(path.read_bytes())
    if report.get("status") == "running":
        # A process terminated before finalization. Replay completed records,
        # never resubmit the outstanding call with uncertain billing.
        journal = path.with_name(path.name + ".pending")
        saved = []
        pending = None
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if "pending" in row:
                    index = row["pending"]
                    if (
                        pending is not None
                        or type(index) is not int
                        or index != len(saved)
                        or index >= len(report["plan"])
                    ):
                        raise ValueError("invalid pending probe")
                    pending = report["plan"][index]
                else:
                    saved.append(row)
                    pending = None
        if pending is not None:
            saved.append(dict(pending, error="interrupted"))
        report["results"] = saved
        report.update(cost_summary(report))
    return report


def validated_results(report):
    """Return only a receipt consistent with its saved probe plan."""
    plan_rows, saved = report.get("plan", []), report.get("results", [])
    if report.get("schema") != 1 or not saved or len(saved) > len(plan_rows):
        raise ValueError("expected a live report with its probe plan")
    # Detect accidental edits to the plan. This is not a signature.
    if report.get("plan_sha256") != plan_digest(report):
        raise ValueError("changed probe plan")
    if report.get("status") not in {"running", "stopped", "partial", "complete"}:
        raise ValueError("invalid live report status")
    provider = report["provider"]
    if provider not in KEYS:
        raise ValueError("invalid provider")
    if report["status"] in {"complete", "partial"}:
        # Both final states are written after reaching the end of the plan.
        # Stopped processes and journals may only have a prefix.
        failed = any("error" in row for row in saved)
        if len(saved) != len(plan_rows) or failed != (report["status"] == "partial"):
            raise ValueError("inconsistent final receipt status")
    seen = set()
    for old, planned in zip(saved, plan_rows):
        probe = PROBES[old["probe"]]
        body = payload(provider, old["model"], probe, old["endpoint"])
        if hashlib.sha256(encode_body(body)).hexdigest() != old["probe_sha256"]:
            raise ValueError(f"probe changed: {old['probe']}")
        # Direct count requests have no price-dependent routing fields.
        # Also check the outer request, which selects the model for Gemini.
        if provider != "openrouter":
            wire = encode_body(count_body(provider, old["model"], body))
            if (
                old["endpoint"] != "count"
                or old.get("betas") != body.get("betas")
                or planned.get("betas") != body.get("betas")
                or hashlib.sha256(wire).hexdigest() != planned["request_sha256"]
            ):
                raise ValueError("direct count request changed")
            if "error" not in old and old.get("upstream") != provider:
                raise ValueError("unexpected count provider")
        if "modalities" in old:
            details = old["modalities"]
            if (
                provider != "gemini"
                or not isinstance(details, dict)
                or any(
                    k not in MODALITIES or type(n) is not int or n < 0
                    for k, n in details.items()
                )
                or sum(details.values()) != old.get("live_tokens")
            ):
                raise ValueError("inconsistent count modalities")
        if not plain_text(probe) and ("raw_tokens" in old or "raw_quality" in old):
            raise ValueError("unexpected raw count for structured probe")
        pair = (old["model"], old["probe"])
        # Compare JSON identities. Python equality treats true as 1, even
        # inside a nested breakdown or usage limit.
        received = {key: old[key] for key in planned if key in old}
        if pair in seen or digest(received) != digest(planned):
            raise ValueError("duplicate or changed probe receipt")
        seen.add(pair)
        if "error" not in old:
            check_observation(old)
            if not router.served_matches(
                planned["model"],
                planned["canonical"],
                planned["endpoint"],
                old.get("served"),
                old.get("upstream"),
            ):
                raise ValueError("unexpected served model")
    cost_summary(report)
    return saved


def hosted_changes(baseline, provider, rows):
    """Separate hosted count changes from local changes and rerouting."""
    if baseline["provider"] != provider:
        raise ValueError("baseline must use the same provider")
    previous = {(r["model"], r["probe"]): r for r in validated_results(baseline)}
    compared = Tally()
    skipped = Tally()
    for row in rows:
        old = previous.pop((row["model"], row["probe"]), None)
        if old is None:
            skipped["new"] += 1
        elif "error" in old or "error" in row:
            skipped["failed"] += 1
        elif not all(router.known_upstream(x.get("upstream")) for x in (old, row)):
            skipped["unknown_upstream"] += 1
        elif any(
            old[k] != row[k]
            for k in ("endpoint", "probe_sha256", "output_limit", "local_model")
        ):
            skipped["different_input"] += 1
        elif any(old[k] != row[k] for k in ("canonical", "served", "upstream")):
            skipped["different_route"] += 1
        else:
            change = row["live_tokens"] - old["live_tokens"]
            row["hosted_input_change"] = change
            compared["higher" if change > 0 else "lower" if change < 0 else "same"] += 1
    return {
        "baseline_sha256": digest(baseline),
        "comparable": compared.total(),
        "changes": dict(compared),
        "excluded": dict(skipped),
        "baseline_only": len(previous),
    }


def replay(report, cache, counter_cls, baseline=None):
    """Recount the same observed requests with the installed library."""
    from tocolo import model_info

    saved = validated_results(report)
    provider = report["provider"]
    rows = []
    for local, group_rows in groupby(saved, key=lambda row: row["local_model"]):
        require_local_id(local, model_info)
        with counter_cls(local, cache=cache) as counter:
            for old in group_rows:
                row = dict(old)
                row.pop("hosted_input_change", None)
                if "error" not in old:
                    latest = estimate(
                        counter, provider, local, PROBES[old["probe"]], old["endpoint"]
                    )
                    row.update(previous_local_tokens=old["local_tokens"], **latest)
                rows.append(row)
    summary = score(rows)
    changes = Tally()
    for row in rows:
        if "diff" in row:
            previous = row["previous_local_tokens"] - row["live_tokens"]
            change = abs(row["diff"]) - abs(previous)
            changes["worse" if change > 0 else "better" if change < 0 else "equal"] += 1
    result = {
        "schema": 1,
        "status": "replay",
        "provider": provider,
        "results": rows,
        "unattempted": len(report["plan"]) - len(saved),
        "source_sha256": digest(report),
        **cost_summary(report),
        "absolute_error_change": dict(changes),
        "summary": summary,
    }
    if baseline is not None:
        result["hosted_comparison"] = hosted_changes(baseline, provider, rows)
    return result


def check_output(path, kind):
    """Let dry runs replace earlier plans and replays replace earlier replays."""
    if (
        path.suffix == ".pending"
        or path.with_name(path.name + ".pending").exists()
        or path.resolve()
        in {
            (LIVE / name).resolve()
            for name in ("openrouter.json", "openrouter-weekly.json")
        }
    ):
        raise ValueError("choose an output separate from catalogs and recovery files")
    if path.exists():
        if kind in {"plan", "replay"} and path.is_file():
            previous = json.loads(path.read_bytes())
            if (
                isinstance(previous, dict)
                and previous.get("schema") == 1
                and previous.get("status") == kind
            ):
                return
        raise ValueError("choose a new --out path to preserve existing receipts")


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--provider", choices=KEYS, default="openrouter")
    ap.add_argument(
        "--models", help="auto or comma-separated IDs, optionally remote=local"
    )
    ap.add_argument("--cache", help="local Tocolo tokenizer cache")
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="fetch public OpenRouter lists without credentials",
    )
    ap.add_argument("--suite", choices=SUITES, default="smoke")
    ap.add_argument(
        "--top-text",
        type=int,
        default=0,
        metavar="N",
        help="inspect the first N weekly text listings with --models auto",
    )
    ap.add_argument(
        "--top-embeddings",
        type=int,
        default=0,
        metavar="N",
        help="inspect the first N weekly embedding listings with --models auto",
    )
    ap.add_argument(
        "--include-free",
        action="store_true",
        help="also allow explicitly listed, zero-priced :free variants in auto mode",
    )
    ap.add_argument(
        "--shard", type=int, default=1, help="one-based partition of auto routes"
    )
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument(
        "--budget-usd",
        default="0.25",
        help="OpenRouter reserve and key cap. Direct count endpoints have no quoted price",
    )
    ap.add_argument(
        "--budget-tokens",
        type=int,
        default=1_000_000,
        help="input + output planning reserve",
    )
    ap.add_argument(
        "--execute", action="store_true", help="send live probes, requires --out"
    )
    ap.add_argument(
        "--expect-plan",
        type=Path,
        help="execute only if this reviewed dry run still matches",
    )
    ap.add_argument("--replay", type=Path, help="recount an existing receipt offline")
    ap.add_argument(
        "--baseline",
        type=Path,
        help="compare hosted usage to an older receipt during replay",
    )
    ap.add_argument("--out", type=Path, help="JSON report path")
    args = ap.parse_args()
    from tocolo import Counter, CounterPool, model_info

    if args.baseline and not args.replay:
        ap.error("--baseline requires --replay")
    if min(args.top_text, args.top_embeddings) < 0:
        ap.error("weekly listing counts cannot be negative")
    if (args.top_text or args.top_embeddings or args.include_free) and (
        args.provider != "openrouter" or args.models != "auto"
    ):
        ap.error(
            "weekly selections and --include-free require OpenRouter --models auto"
        )
    if args.expect_plan and not args.execute:
        ap.error("--expect-plan requires --execute")
    if args.out:
        check_output(
            args.out, "live" if args.execute else "replay" if args.replay else "plan"
        )
    if args.replay:
        if args.execute or args.refresh or args.models:
            ap.error("--replay is offline and uses the original selection")
        if args.out and args.out.resolve() == args.replay.resolve():
            ap.error("choose an output distinct from the live receipt")
        result = replay(
            read_receipt(args.replay),
            args.cache,
            Counter,
            read_receipt(args.baseline) if args.baseline else None,
        )
        if args.out:
            write(args.out, result)
        summary = {
            **result["summary"],
            "unattempted": result["unattempted"],
            "absolute_error_change": result["absolute_error_change"],
        }
        if args.baseline:
            summary["hosted_comparison"] = result["hosted_comparison"]
        print(json.dumps(summary | cost_summary(result)))
        return int(bool(result["summary"]["failed"] or result["unattempted"]))
    if args.execute and args.out is None:
        ap.error("use a new --out path for each live run")
    if not args.models or (
        args.provider != "openrouter" and (args.models == "auto" or args.refresh)
    ):
        ap.error("supply --models (auto and --refresh are OpenRouter only)")
    args.budget_usd = router.money(args.budget_usd)
    if args.budget_tokens <= 0 or not 1 <= args.shard <= args.shards:
        ap.error("expected a positive budget and 1 <= shard <= shards")
    if args.shards != 1 and args.models != "auto":
        ap.error("sharding requires --models auto")
    report, routes = plan(args, Counter, model_info, CounterPool)
    print(
        f"{report['selected_routes']} routes, {report['selected_local_ids']} local IDs, {report['totals']}"
    )
    if report["skipped"]:
        print("Excluded", dict(Tally(report["skipped"].values())))
    if args.execute:
        if args.expect_plan:
            match_plan(args.expect_plan, report)
        execute(report, routes, args.out)
        print(json.dumps(report["summary"] | cost_summary(report)))
        return int(report["status"] != "complete")
    if args.out:
        write(args.out, report)
    else:
        for row in report["plan"]:
            print(
                row["model"],
                row["local_model"],
                row["probe"],
                row["local_tokens"],
                row["quality"],
            )
    print("Plan only. No inference or count requests sent.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyError, RuntimeError, ValueError, OSError) as error:
        print(f"Stopped: {error}", file=sys.stderr)
        raise SystemExit(2) from None
