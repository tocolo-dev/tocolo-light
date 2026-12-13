"""Serialization and assertions shared by the local contract checks."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
# These fields select an engine. Two artifacts with the same bytes can still
# need different tokenization rules.
PIN_FIELDS = ("sha256", "format", "chunking", "pattern", "ordinary_vocab_size")
BUNDLED_MODELS = (
    "gpt-4o",
    "text-embedding-3-small",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
)
# Profiles whose stream and budget contracts must be present in a full release.
RELATION_MODELS = (
    "BAAI/bge-large-en-v1.5",
    "gpt-4o",
    "gemini-2.5-pro",
    "Qwen/Qwen3-8B",
    "claude-opus-5-5",
    "skt/A.X-K2",
    "nlpai-lab/KURE-v3",
    "nlpai-lab/KURE-Reranker-nano",
    "kakaocorp/kanana-2-3b-embedding",
)
BUDGET_MODELS = (
    *BUNDLED_MODELS,
    "claude-opus-5-5",
    "amazon.nova-micro-v1:0",
    "grok-4.7",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise AssertionError(message)


def check_benchmark_method(model, method, digest):
    # Hosted estimates can succeed with an unrelated fallback when the cache
    # is incomplete. Timings must refer to the intended tokenizer.
    require(method.endswith(":" + digest), f"expected the pinned artifact for {model}")


def quickstart(language, root=ROOT):
    """Read the single runnable example for a language from the consumer README."""
    text = (root / "README.md").read_text(encoding="utf-8")
    marker = f"```{language}\n"
    require(text.count(marker) == 1, f"expected one {language} quickstart")
    body, end, _ = text.split(marker)[1].partition("\n```")
    require(end and body.strip(), f"incomplete {language} quickstart")
    return body + "\n"


def expect(actual, expected):
    """Match explicitly promised fields, tolerating unrelated new result fields."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f"expected an object, got {actual!r}")
        for key, value in expected.items():
            require(key in actual, f"missing field {key} in {actual!r}")
            try:
                expect(actual[key], value)
            except AssertionError as exc:
                raise AssertionError(f"{key}: {exc}") from exc
    elif isinstance(expected, list):
        require(isinstance(actual, list), f"expected an array, got {actual!r}")
        require(
            len(actual) == len(expected),
            f"array length {len(actual)} != {len(expected)}",
        )
        for index, value in enumerate(expected):
            try:
                expect(actual[index], value)
            except AssertionError as exc:
                raise AssertionError(f"[{index}]: {exc}") from exc
    else:
        require(
            type(actual) is type(expected) and actual == expected,
            f"expected {expected!r}, got {actual!r}",
        )


def check_runtime_pin(origin, actual, source):
    """Compare the public Artifact fields, excluding generator-only provenance."""

    def runtime(pin):
        fields = (
            *PIN_FIELDS,
            "bytes",
            "license",
            "revision",
            "url",
            "speech_voices",
            "embedding_special_tokens",
        )
        result = {k: pin.get(k) for k in fields}
        template = pin.get("user_template")
        if template is not None:
            result["user_template"] = {
                k: template.get(k)
                for k in ("style", "fixed_tokens", "sha256", "delimiters")
            }
            for key in ("trim", "scalar_only"):
                result["user_template"][key] = template.get(key, False)
        return result

    observed, expected = runtime(actual), runtime(source)
    try:
        # Also reject stale optional fields or voices absent from this release.
        expect(observed, expected)
        expect(expected, observed)
    except AssertionError as exc:
        raise AssertionError(f"{origin}: {exc}") from exc


def outcome(test):
    try:
        detail = test()
        return {"status": "passed", **(detail or {})}
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def rejects(operation, fragment):
    try:
        operation()
    except ValueError as exc:
        require(
            fragment.lower() in str(exc).lower(), f"expected {fragment!r}, got {exc}"
        )
    else:
        raise AssertionError(f"expected error containing {fragment!r}")


def direct_cases():
    """Local regression targets on the same synthetic bodies as the direct CLI."""
    import direct_inputs as probes

    def case(provider, model, op, name, total, **breakdown):
        body = probes.request(provider, model, probes.PROBES[name])
        return {
            "id": f"direct.{name}",
            "model": model,
            "payload": {"op": op, "request": body},
            "expected": {"quality": "estimate", "total": total, "breakdown": breakdown},
        }

    # See docs/studies/direct-preflights.md. Check the file contribution
    # separately from the message and any function call that returned it.
    for name, total, pdf in (
        ("figure_only", 355, 345),
        ("caption_near", 373, 363),
        ("caption_far", 699, 689),
        ("single_bar", 35, 25),
        ("diagram_high", 883, 873),
        ("diagram_low", 30, 20),
        # The same 30 non-file tokens in both direct Responses histories.
        ("returned_high", 1478 + 30, 1478),
        ("returned_low", 647 + 30, 647),
    ):
        row = case("openai", "gpt-5.5", "openai_responses", name, total, pdf=pdf)
        row["requires_pdf"] = True
        row["warning"] = "page layout"
        yield row

    # The estimates include history markers on prior assistant turns. Keep
    # grouped citations separate from those attached to different spans.
    op = "anthropic_messages_detailed"
    for name, total, framing, warning in (
        ("prior_none", 601, 567, "anthropic_citation_overhead_estimated"),
        ("prior_one", 617, 583, "anthropic_citation_history_estimated"),
        ("prior_separate", 633, 599, "anthropic_citation_history_estimated"),
        ("prior_joined", 621, 587, "anthropic_citation_history_estimated"),
        ("manual", 593, 36, "anthropic_manual_thinking_overhead_estimated"),
        ("manual_beta", 611, 54, "anthropic_interleaved_thinking_overhead_estimated"),
    ):
        row = case("anthropic", "claude-sonnet-4-6", op, name, total, framing=framing)
        row["warning"] = warning
        yield row
    yield case("anthropic", "claude-opus-5-5", op, "reversed_results", 535, tools=505)


def wasm_expectation(case, model, slim):
    """The slim archive omits bundled encodings and both builds omit PDF inspection."""
    if (
        slim
        and not model.get("artifact")
        and model["backend"] in ("cl100k_base", "o200k_base", "proxy", "measured_o200k")
    ):
        return {"error": "bundled"}
    if case.get("requires_pdf"):
        return {"error": "PDF inspection requires"}
    op = case["payload"]["op"]
    if op == "estimate_file_sampled":
        return {"expected": {"estimate_file_sampled_available": False}}
    if op == "pdf_file":
        # Verify deliberate feature exclusion, not an incidental JS TypeError.
        return {"expected": {"pdf_bytes_available": False}}
    return case


def operation_cases():
    """Use the native binding fixtures as the canonical text, image and audio cases."""
    bindings = read(FIXTURES / "binding_contract.json")
    cases = read(FIXTURES / "contracts/operations.json")
    cases.extend(read(FIXTURES / "contracts/currency.json"))
    cases.extend(direct_cases())
    # One full pair per recipe and tokenizer. Include an embedded NUL and
    # a decomposed Hangul example in the installed-client checks.
    pairs = read(FIXTURES / "rerank_pairs.json")
    samples = {
        "kure_base_default": 0,
        "kure_nano": 13,
        "bge_m3": 4,
        "minilm_v2": 10,
        "nemotron_3_5_default": 15,
        "llama_nemotron_v2": 16,
    }
    for group in pairs["groups"]:
        model = group["models"][0][0]
        index = samples.get(group["recipe"], 2)
        query, document = pairs["pairs"][index]
        cases.append(
            {
                "id": f"pair.{model}",
                "model": model,
                "payload": {"op": "rerank_pair", "query": query, "document": document},
                "expected": {
                    "tokens": group["counts"][index],
                    "unit": "tokens",
                    "quality": "exact",
                    "method": f"rerank_pair:{group['recipe']}:tokenizer.json:{group['sha256']}",
                },
            }
        )
    for group, op, fields in [
        ("recount_cases", "recount", ("text",)),
        ("text_cases", "text", ("text",)),
        ("vision_cases", "image", ("width", "height", "detail")),
        ("audio_cases", "audio", ("frames", "sample_rate", "direction")),
    ]:
        for row in bindings[group]:
            cases.append(
                {
                    "id": row["id"],
                    "model": row["model"],
                    "payload": {"op": op, **{k: row[k] for k in fields}},
                    "expected": {
                        k: row[k]
                        for k in ("tokens", "unit", "quality", "method")
                        if k in row
                    },
                }
            )
    require(len({c["id"] for c in cases}) == len(cases), "duplicate contract ID")
    return cases


def korean_artifacts(rows):
    """Only verified exact checkpoints from the reviewed Korean providers."""
    providers = set(read(FIXTURES / "korean_text.json")["providers"])
    return {
        row["artifact"]
        for row in rows
        if row.get("provider") in providers and row["backend"] == "artifact"
    }


def embedding_processor_pins():
    """Public single-sequence checkpoints with an independent reference processor."""
    pins = read(ROOT / "data/artifacts.json")
    return {
        row["id"]: pins[row["id"]]
        for row in read(ROOT / "data/models.json")
        if row["task"] == "embedding"
        and row.get("artifact") == row["id"]
        and pins[row["id"]].get("format", "tokenizer.json") == "tokenizer.json"
    }


def _reconciles(row):
    return (
        type(row["error"]) is type(row["local"]) is type(row["observed"]) is int
        and row["observed"] > 0
        and row["local"] >= 0
        and row["error"] == row["local"] - row["observed"]
    )


def check_usage_replay(recorded, recordings):
    """Apply the same replay gate in the worker and to saved release evidence."""
    from recorded_requests import check as check_requests

    check_requests(recorded.get("complex_inputs", []), recordings)
    usage = recorded.get("records", [])
    expected_usage = Counter(
        (p["url"], p["model"], kind, count)
        for p in recordings if p["file"].startswith("usage-")
        for kind, count in p["observations"].items()
    )
    require(
        all(_reconciles(r) for r in usage)
        and Counter((r["source"], r["model"], r["kind"], r["observed"]) for r in usage)
        == expected_usage
        and Counter((row["model"].split("-")[0], row["kind"]) for row in usage)
        == {
            ("amazon.nova", "single_input"): 4,
            ("amazon.nova", "routed_input"): 1,
            ("grok", "routed_input"): 1,
            ("amazon.nova", "reply"): 4,
            ("grok", "reply"): 2,
        },
        "incomplete Nova or Grok replay or inconsistent counts",
    )
    for prefix, name, endpoints in [
        ("router", "OpenRouter", {"embeddings", "chat/completions"}),
        (
            "direct",
            "direct",
            {"messages", "generateContent", "responses", "embeddings"},
        ),
    ]:
        rows = recorded.get(prefix + "_inputs", [])
        # A relabeled embedding could otherwise bypass the postprocessor or
        # exactness checks while all endpoint and recording counts still agree.
        expected = {
            p["sha256"]: p["expect"]
            for p in recordings if p["file"].startswith(prefix + "-")
        }
        require(
            len(rows) == len(expected) > 0
            and {r["recording_sha256"] for r in rows} == expected.keys()
            and {r["endpoint"] for r in rows} == endpoints
            and len({r["wire_sha256"] for r in rows}) == len(rows)
            and all(
                _reconciles(r)
                and {k: r[k] for k in ("model", "endpoint", "observed")}
                == expected[r["recording_sha256"]]
                for r in rows
            ),
            f"incomplete or inconsistent {name} request replay",
        )
        if prefix == "router":
            pins = embedding_processor_pins()
            # Determine eligibility from the catalog, so one missing result
            # cannot hide among successful comparisons with the processor.
            framed = [
                r
                for r in rows
                if r["endpoint"] == "embeddings" and r.get("model") in pins
            ]
            require(
                framed
                and sum(r.get("processed") is not None for r in rows) == len(framed)
                and all(
                    type(r.get("processed")) is type(r.get("raw")) is int
                    and r["raw"] >= 0
                    and r["processed"] - r["raw"]
                    == pins[r["model"]].get("embedding_special_tokens", 0)
                    and r["processed"] == r["local"]
                    for r in framed
                ),
                "missing or inconsistent embedding processor replay",
            )
        if prefix == "direct":
            require(
                all(
                    r["error"] == 0 and r["local_quality"] == "exact"
                    for r in rows
                    if r["endpoint"] == "embeddings"
                ),
                "OpenAI embedding receipt regression",
            )
