"""Replay source-disjoint, text-only public Anthropic Messages recordings."""

import gzip
import hashlib
import json

import yaml
from lexcount import Counter
from common import FIXTURES, ROOT, read, require, sha


def replay(cache, refs):
    rows = []
    seen = set()
    for source in read(ROOT / "verification/references.json"):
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
    require(rows, "empty external source holdout")
    baseline = read(FIXTURES / "contracts/holdout-baseline.json")
    require(seen == set(baseline), "source holdout inventory changed")
    review = []
    for row in rows:
        before = baseline[row["request_sha256"]]
        if abs(row["error"]) > abs(before) or min(0, row["error"]) < min(0, before):
            review.append(row["request_sha256"])
    return {
        "status": "review" if review else "passed",
        "regressions": review,
        "records": rows,
        "scope": "originally source-held-out, now regression evidence after prefill review",
        "source_revision": "30d4d939c4b48b45115c2c1a95332d1d0688277c",
    }
