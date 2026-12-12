"""Serialization and assertions shared by the local contract checks."""

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
BUNDLED_MODELS = (
    "gpt-4o",
    "text-embedding-3-small",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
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


def operation_cases():
    """Use the native binding fixtures as the canonical text, image and audio cases."""
    bindings = read(FIXTURES / "binding_contract.json")
    cases = read(FIXTURES / "contracts/operations.json")
    cases.extend(read(FIXTURES / "contracts/currency.json"))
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


def check_usage_replay(recorded, recordings):
    """Apply the same replay gate in the worker and to saved release evidence."""
    usage = recorded.get("records", [])
    require(
        Counter((row["model"].split("-")[0], row["kind"]) for row in usage)
        == {
            ("amazon.nova", "single_input"): 4,
            ("amazon.nova", "routed_input"): 1,
            ("grok", "routed_input"): 1,
            ("amazon.nova", "reply"): 4,
            ("grok", "reply"): 2,
        },
        "incomplete Nova or Grok replay",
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
        expected = {
            p["sha256"] for p in recordings if p["file"].startswith(prefix + "-")
        }
        require(
            len(rows) == len(expected) > 0
            and {r["recording_sha256"] for r in rows} == expected
            and {r["endpoint"] for r in rows} == endpoints
            and len({r["wire_sha256"] for r in rows}) == len(rows)
            and all(
                type(r["error"]) is type(r["local"]) is type(r["observed"]) is int
                and r["observed"] > 0
                and r["local"] >= 0
                and r["error"] == r["local"] - r["observed"]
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
