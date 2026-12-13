"""Public OpenRouter catalog matching and conservative planning. No network or keys."""

import json
import math
import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path

API = "https://openrouter.ai/api/v1"
CHAT = "chat/completions"
EMBED = "embeddings"
LISTS = {CHAT: "models", EMBED: "embeddings/models"}
WEEKLY = {
    CHAT: "models?output_modalities=text&sort=top-weekly",
    EMBED: "models?output_modalities=embeddings&sort=top-weekly",
}

# The offline resolver and live planner share these reviewed provider-qualified
# names. Checkpoint and canonical mappings also need current listing evidence.
NAMES = json.loads(
    (Path(__file__).resolve().parents[2] / "data/openrouter_aliases.json").read_bytes()
)
ALIASES = NAMES["alias"]
# OpenRouter lists these Pro reasoning modes as the same underlying models.
# Keep the crosswalk local to the planner so a mode cannot reuse a public
# calibration or pricing alias. See https://openrouter.ai/openai/gpt-6-luna-pro-20260922
_PRO_ESTIMATES = {
    f"openai/{model}-pro": (model, date)
    for model, date in (
        ("gpt-6-astra", "20260903"),
        ("gpt-6-sol", "20260922"),
        ("gpt-6-luna", "20260922"),
        ("gpt-6.1-sol", "20260929"),
        ("gpt-6.1-terra", "20261026"),
        ("gpt-6.2-sol", "20261117"),
        ("gpt-6.2-astra", "20261117"),
    )
}
# Only these standard embeddings qualify for the Perplexity search exception.
PPLX_EMBEDDINGS = {f"perplexity/pplx-embed-v1-{size}" for size in ("0.6b", "4b")}


class FailedRequest(RuntimeError):
    cost_usd = None

    def __init__(self, code):
        self.code = code
        super().__init__(f"request failed ({code})")


def known_upstream(value):
    return (
        isinstance(value, str)
        and len(value) <= 100
        and bool(value.strip())
        and value.isprintable()
    )


def tokens(value):
    if type(value) is not int or value < 0:
        raise FailedRequest("invalid usage")
    return value


# OpenRouter sometimes returns a vendor's native embedding name. Accept
# only observed (route, upstream, served) triples, never an arbitrary suffix.
# ReqLLM cfae953f, test/support/fixtures/openrouter/*/embed_basic.json.
_EMBEDDING_NAMES = {
    "google/gemini-embedding-001": ("Google AI Studio", "gemini-embedding-001"),
    "mistralai/mistral-embed-2312": ("Mistral", "mistral-embed-2312"),
    **{name: ("Perplexity", name.split("/", 1)[1]) for name in PPLX_EMBEDDINGS},
    "openai/text-embedding-3-small": ("OpenAI", "text-embedding-3-small"),
    "openai/text-embedding-3-large": ("OpenAI", "text-embedding-3-large"),
    "openai/text-embedding-ada-002": ("OpenAI", "text-embedding-ada-002-v2"),
    **{
        name.lower(): ("DeepInfra", name)
        for name in (
            "BAAI/bge-base-en-v1.5",
            "BAAI/bge-large-en-v1.5",
            "BAAI/bge-m3",
            "Qwen/Qwen3-Embedding-4B",
            "Qwen/Qwen3-Embedding-8B",
            "sentence-transformers/all-MiniLM-L12-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/paraphrase-MiniLM-L6-v2",
        )
    },
}


def served_matches(model, canonical, endpoint, served, upstream):
    if not isinstance(served, str) or not served:
        return False
    return served in (model, canonical) or (
        endpoint == EMBED and _EMBEDDING_NAMES.get(model) == (upstream, served)
    )


def observation(response, model, canonical, endpoint):
    """Keep measured usage and provenance only, including on archived replay."""
    usage = response.get("usage") or {}
    if not isinstance(usage, dict):
        raise FailedRequest("provider error")
    # The gateway can charge for an unusable result, e.g. a redirect to a
    # different served model. Preserve only its reported charge on failure.
    cost = usage.get("cost")
    charge = str(money(cost)) if cost is not None else None
    try:
        if "error" in response or usage.get("is_byok"):
            raise FailedRequest("provider error")
        observed = _measured(response, usage, model, canonical, endpoint)
    except FailedRequest as exc:
        exc.cost_usd = charge
        raise
    if charge is not None:
        observed["cost_usd"] = charge
    elif endpoint == CHAT:
        raise FailedRequest("missing cost")
    return observed


def _valid_embedding(values):
    # JSON floats are Decimal on the live path and float in older recordings.
    if not isinstance(values, list) or not values:
        return False
    return all(
        type(v) is int
        or (type(v) is float and math.isfinite(v))
        or (isinstance(v, Decimal) and v.is_finite())
        for v in values
    )


def _measured(response, usage, model, canonical, endpoint):
    served = response.get("model")
    if not served_matches(model, canonical, endpoint, served, response.get("provider")):
        raise FailedRequest("unverified served model")
    observed = {"live_tokens": tokens(usage.get("prompt_tokens")), "served": served}
    upstream = response.get("provider")
    if known_upstream(upstream):
        observed["upstream"] = upstream
    if endpoint == CHAT:
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise FailedRequest("missing chat result")
        choice = choices[0]
        if (
            not isinstance(choice, dict)
            or choice.get("error")
            or choice.get("finish_reason") not in ("stop", "length", "tool_calls")
            or not isinstance(choice.get("message"), dict)
        ):
            raise FailedRequest("incomplete provider response")
        observed["completion_tokens"] = tokens(usage.get("completion_tokens"))
    else:
        data = response.get("data")
        if (
            not isinstance(data, list)
            or len(data) != 1
            or not isinstance(data[0], dict)
            or tokens(data[0].get("index")) != 0
            or not _valid_embedding(data[0].get("embedding"))
            or tokens(usage.get("completion_tokens", 0)) != 0
        ):
            raise FailedRequest("invalid embedding result")
    if "total_tokens" in usage and tokens(usage["total_tokens"]) != (
        observed["live_tokens"] + observed.get("completion_tokens", 0)
    ):
        raise FailedRequest("inconsistent total usage")
    return observed


def money(value):
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("invalid price") from None
    if not n.is_finite() or n < 0 or n > 1_000_000 or n.as_tuple().exponent < -30:
        raise ValueError("invalid price")
    return n


def rates(pricing):
    """Reject unpriced routes. Round up and include time and long-context tiers."""
    if not isinstance(pricing, dict) or not pricing:
        raise ValueError("invalid rate card")
    extra = pricing.get("overrides", [])
    if not isinstance(extra, list) or not all(isinstance(tier, dict) for tier in extra):
        raise ValueError("invalid rate tiers")
    tiers = [pricing, *extra]
    unit = Decimal("1e-12")

    def high(field, default=None):
        base = pricing.get(field, default)
        return max(money(tier.get(field, base)) for tier in tiers).quantize(
            unit, rounding=ROUND_CEILING
        )

    return (
        high("prompt"),
        max(high("completion"), high("internal_reasoning", 0)),
        high("request", 0),
    )


@dataclass(frozen=True)
class Route:
    remote: str
    local: str
    endpoint: str
    match: str
    tools: bool
    prices: tuple[Decimal, Decimal, Decimal]
    canonical: str
    context_window: int | None = None
    output_parameter: str = "max_tokens"
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None

    @property
    def output(self):
        if self.endpoint != CHAT:
            return 0
        # Some reasoning endpoints require a larger minimum. Reserve every
        # token requested even if the provider returns no visible content.
        return 16 if self.output_parameter == "max_completion_tokens" else 1

    def fits(self, counts):
        # Embedding input caps already reserve the checkpoint's markers.
        # Both the host and the local context window see the framed total.
        total = counts["local_tokens"]
        prompt = counts["raw_tokens"] if self.endpoint == EMBED else total
        return (
            (self.context_window is None or total + self.output <= self.context_window)
            and (self.max_input_tokens is None or prompt <= self.max_input_tokens)
            and (
                self.max_output_tokens is None or self.output <= self.max_output_tokens
            )
        )

    def quote(self, local, prompt_bytes):
        # Room for wrappers, role labels and tool schema expansion. This is
        # planning headroom, NOT an assertion about a provider's private frame.
        input_rate, output_rate, fee = self.prices
        output = self.output
        reserve = max(2 * local, prompt_bytes) + 128
        return {
            "projected_usd": str(local * input_rate + output * output_rate + fee),
            "reserved_usd": str(reserve * input_rate + output * output_rate + fee),
            "reserved_tokens": reserve + output,
            "output_limit": output,
        }

    def body(self, payload):
        body = {**payload, "model": self.remote}
        prompt, completion, request = self.prices
        max_price = {"prompt": float(prompt * 1_000_000), "request": float(request)}
        body["provider"] = {"allow_fallbacks": False, "max_price": max_price}
        if self.endpoint == CHAT:
            body[self.output_parameter] = self.output
            body["provider"]["require_parameters"] = True
            max_price["completion"] = float(completion * 1_000_000)
        else:
            body["encoding_format"] = "float"
        return body


def match(row, catalog, lookup):
    remote = row["id"]
    if remote in _PRO_ESTIMATES and remote.split("/", 1)[1] not in catalog:
        local, date = _PRO_ESTIMATES[remote]
        if row.get("canonical_slug") != f"{remote}-{date}":
            return None, "changed canonical slug"
        if (
            row.get("hugging_face_id")
            or row.get("architecture", {}).get("tokenizer") != "GPT"
        ):
            return None, "changed checkpoint"
        if catalog.get(local, {}).get("backend") != "measured_o200k":
            return None, "changed local estimate"
        return local, "mode estimate"
    if remote in ALIASES:
        return ALIASES[remote], "alias"
    if remote in NAMES["checkpoint"]:
        target = NAMES["checkpoint"][remote]
        if row.get("hugging_face_id") != target:
            return None, "changed checkpoint"
        return target, "checkpoint"
    if remote in NAMES["canonical"]:
        target = NAMES["canonical"][remote]
        slug = target if "/" in target else f"{remote.split('/')[0]}/{target}"
        # Model Studio moved the native alias to 0902 on 2026-09-05.
        # https://www.alibabacloud.com/en/notice/model_studio_update_notice_for_qwen38max_models_863
        if remote == "qwen/qwen3.8-max-0902":
            slug = "qwen/qwen3.8-max-20260902"
        elif remote in ("nvidia/nemotron-3.5-embed-1b", "nvidia/nemotron-3.5-embed-8b"):
            # OpenRouter identifies the release and size but omits the precision
            # and checkpoint. Reject a newly listed, conflicting checkpoint.
            slug = f"{remote}-20261021"
            if row.get("hugging_face_id") not in (None, "", target):
                return None, "changed checkpoint"
        if row.get("canonical_slug") != slug.lower():
            return None, "changed canonical slug"
        return target, "canonical"
    if remote.startswith("anthropic/claude-"):
        return remote.split("/", 1)[1].replace(".", "-"), "alias"
    # Resolve inside the library, retaining its provider checks. Do not
    # silently buy a probe on a dated-snapshot fallback.
    for name, kind in ((remote, "route"), (row.get("canonical_slug"), "canonical")):
        if (
            not name
            or name.split("/", 1)[0] != remote.split("/", 1)[0]
            or "/" not in name
        ):
            continue
        try:
            local = lookup("openrouter/" + name)["id"]
        except ValueError:
            local = name
        if (
            local in catalog
            and local.rsplit("/", 1)[-1].lower() == name.split("/", 1)[1].lower()
        ):
            return local, kind
    checkpoint = row.get("hugging_face_id")
    # An unreviewed publisher alias may refer to a pinned checkpoint only
    # when the full model name (including version and size) still matches.
    if (
        isinstance(checkpoint, str)
        and "/" in checkpoint
        and checkpoint in catalog
        and checkpoint.split("/", 1)[1].lower() == remote.split("/", 1)[1].lower()
        and catalog[checkpoint].get("backend") == "artifact"
        and catalog[checkpoint].get("artifact") == checkpoint
    ):
        return checkpoint, "checkpoint"
    return None, "unmapped"


def discover(snapshot, catalog, lookup, specs=None, *, include_free=False):
    """Return probe candidates and the reason for every exclusion."""
    routes = []
    skipped = {}
    seen = set()
    for endpoint in LISTS:
        for row in snapshot[endpoint]["data"]:
            remote = row["id"]
            if remote in seen:
                raise ValueError(f"duplicate model ID {remote}")
            seen.add(remote)
            if specs and remote not in specs:
                continue
            arch = row["architecture"]
            # Only probe an exact :free listing on explicit request. Do not
            # borrow price, endpoint or context limits from the standard route.
            free = (include_free or specs is not None) and remote.endswith(":free")
            base = remote.removesuffix(":free") if free else remote
            provider, _, model_name = base.lower().partition("/")
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", base, re.ASCII):
                skipped[remote] = "variant or moving alias"
            elif (
                "/api/v1/" + endpoint not in row.get("endpoints", [])
                or "text" not in arch["input_modalities"]
                or arch["output_modalities"]
                != ["text" if endpoint == CHAT else "embeddings"]
            ):
                skipped[remote] = "unsupported modality or endpoint"
            elif (
                provider == "openrouter"
                or (
                    provider == "perplexity"
                    and not (endpoint == EMBED and remote in PPLX_EMBEDDINGS)
                )
                # A publisher like NousResearch can serve ordinary chat.
                or "search" in model_name
                or "multi-agent" in model_name
            ):
                skipped[remote] = "search or router"
            elif specs is None and remote == "google/gemini-2.5-pro-preview":
                # OpenRouter lists the preview but /models/google/gemini-2.5-pro-preview/endpoints
                # and ReqLLM cfae953f google_gemini_2_5_pro_preview/basic.json report stable Pro.
                skipped[remote] = "served model differs from listing"
            elif endpoint == CHAT and not {
                "max_tokens",
                "max_completion_tokens",
            }.intersection(row["supported_parameters"]):
                skipped[remote] = "no advertised output limit"
            else:
                if specs and specs[remote]:
                    local, kind = specs[remote], "explicit"
                else:
                    local, kind = match(
                        {**row, "id": base} if free else row, catalog, lookup
                    )
                if local not in catalog:
                    skipped[remote] = kind if local is None else "unmapped"
                    continue
                task = catalog[local]["task"]
                valid_tasks = (
                    {"embedding"} if endpoint == EMBED else {"reasoning", "generation"}
                )
                if task not in valid_tasks:
                    skipped[remote] = "incompatible task"
                    continue
                try:
                    prices = rates(row.get("pricing") or {})
                except ValueError:
                    skipped[remote] = "invalid or missing price"
                    continue
                if free and any(prices):
                    skipped[remote] = "nonzero price for free listing"
                    continue
                limits = catalog[local].get("limits") or {}
                sizes = [row.get("context_length"), limits.get("context_window")]
                window = min(
                    (v for v in sizes if type(v) is int and v > 0), default=None
                )
                routes.append(
                    Route(
                        remote,
                        local,
                        endpoint,
                        kind,
                        "tools" in row["supported_parameters"],
                        prices,
                        row.get("canonical_slug") or remote,
                        context_window=window,
                        output_parameter="max_tokens"
                        if "max_tokens" in row["supported_parameters"]
                        else "max_completion_tokens",
                        max_input_tokens=limits.get("max_input_tokens"),
                        max_output_tokens=limits.get("max_output_tokens"),
                    )
                )
    if specs:
        missing = set(specs) - {route.remote for route in routes}
        if missing:
            raise ValueError(
                "unavailable or unsafe routes: "
                + ", ".join(
                    f"{model} ({skipped.get(model, 'not listed')})"
                    for model in sorted(missing)
                )
            )
    return routes, skipped


def check_limit(key, budget, reserved):
    """A projected amount cannot cap spend. Require a separate credit limit."""
    if (
        key.get("is_management_key") is not False
        or key.get("include_byok_in_limit") is not True
    ):
        raise ValueError("use a non-management key with BYOK included in its limit")
    if (
        key.get("limit") is None
        or key.get("limit_remaining") is None
        or key.get("limit_reset", True) is not None
    ):
        raise ValueError("use a dedicated key with a non-renewing credit limit")
    limit, remaining = money(key["limit"]), money(key["limit_remaining"])
    if limit <= 0 or limit > budget or remaining > limit or remaining < reserved:
        raise ValueError(
            "key cap exceeds --budget-usd or insufficient remaining credits"
        )
