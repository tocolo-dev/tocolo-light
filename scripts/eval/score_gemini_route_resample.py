"""Compare Gemini 4 input usage on identical Chat Completions requests across routes."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from collections import Counter as Frequencies
from contextlib import ExitStack
from pathlib import Path

from score_dubias_routes import RELEASE, ROOT, Counter, request_messages
from score_hosted_probes import load_source

FILE = "gemini-4-route-resample-20261119.tar.zst"
DIGEST = "5503118d16505b1238c4239199baeeb2702faa505916b13b9163d0058986aa64"
MODELS = ("argon", "carbon", "hydrogen", "neon")
PROVIDERS = {
    "google-ai-studio": "Google AI Studio",
    "google-vertex/global": "Google",
    "google-vertex/us": "Google",
}
EXPECTED = {f"query-{i:02}" for i in range(1, 37)}
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def receipts(archive, model, provider, response_ids):
    prefix = f"data/collections/{FILE.removesuffix('.tar.zst')}/{model}/{provider.replace('/', '_')}/"

    def read(name):
        return archive.extractfile(prefix + name).read()

    manifest = json.loads(read("result.json"))
    wire = "google/gemini-4-" + model
    source = {"channel": "openrouter/" + provider, "endpoint": ENDPOINT}
    if manifest["source"] != source or manifest["request"]["model"] != wire:
        raise ValueError("Unexpected collection source or model")
    samples = {s["challenge_id"]: s for s in manifest["samples"]}
    if samples.keys() != EXPECTED or len(manifest["samples"]) != len(samples):
        raise ValueError("Unexpected or duplicate challenges")
    counts, accepted, rows = Frequencies(), set(), {}
    for path in sorted(archive.getnames()):
        if not (path.startswith(prefix + "trace/") and path.endswith(".request.json")):
            continue
        trace = path.removeprefix(prefix).removesuffix(".request.json")
        record = json.loads(read(trace + ".json"))
        q = record["challenge"]
        sample = samples[q]
        if (record["model"], record["route"]) != ("gemini-4-" + model, provider):
            raise ValueError("Trace metadata disagrees with collection")
        request = json.loads(read(trace + ".request.json"))
        if request["body"].get("stream") is not True:
            raise ValueError(f"Expected a streaming request at {trace}")
        messages = request_messages(
            request,
            {
                "wire_model": wire,
                "provider": provider,
                "reasoning_effort": "low",
            },
        )
        expected = [{"role": "user", "content": sample["prompt"]}]
        if sample["system_prompt"]:
            expected.insert(0, {"role": "system", "content": sample["system_prompt"]})
        if messages != expected:
            raise ValueError(f"Manifest/request mismatch for {trace}")
        counts["attempts"] += 1
        try:
            stream = read(trace + ".body.txt")
        except KeyError:
            if record["accepted"] or record.get("usage") or not record.get("error"):
                raise
            counts["missing_stream"] += 1
            continue
        events = [
            json.loads(s[5:])
            for s in stream.splitlines()
            if s.startswith(b"data:") and s[5:].strip() != b"[DONE]"
        ]
        terminal = [
            e for e in events if (e.get("usage") or {}).get("prompt_tokens") is not None
        ]
        if len(terminal) != 1:
            raise ValueError(f"Expected one metered event in {trace}")
        event = terminal[0]
        if (
            event["model"] != wire
            or event["provider"] != PROVIDERS[provider]
            or event["id"] in response_ids
        ):
            raise ValueError(f"Unexpected response identity in {trace}")
        response_ids.add(event["id"])
        usage = event["usage"]
        if record["accepted"]:
            if (
                q in accepted
                or trace.rsplit("/", 1)[0] != sample["evidence_path"]
                or record["responseId"] != sample["response_id"]
                or sample["response_id"] != event["id"]
                or record["responseModel"] != wire
                or sample["response_model"] != wire
                or sample["actual_channel"] != source["channel"]
                or sample["provider_reported"] != event["provider"]
                or record["providerReported"] != event["provider"]
                or record["usage"] != usage
                or sample["usage"] != usage
            ):
                raise ValueError(f"Contradictory accepted sample in {trace}")
            accepted.add(q)
        else:
            counts["metered_retries"] += 1
        row = (messages, usage["prompt_tokens"])
        if rows.setdefault(q, row) != row:
            raise ValueError(f"Retry changed the prompt or input total for {trace}")
    if accepted != EXPECTED:
        raise ValueError(f"Incomplete accepted samples for {model} {provider}")
    return rows, dict(counts)


def score(rows, cache):
    candidates = ("gemini-4-argon", "gemini-4-neon", "gemini-2.5-pro", "gpt-4o")
    details, metrics = {}, {}
    with ExitStack() as stack:
        counters = {k: stack.enter_context(Counter(k, cache=cache)) for k in candidates}
        for q, (messages, total) in sorted(rows.items()):
            raw = {}
            for name, c in counters.items():
                if "missing_asset" in c.text("")["method"]:
                    raise ValueError(f"Missing tokenizer for {name}")
                raw[name] = sum(c.text(m["content"])["tokens"] for m in messages)
            details[q] = {
                "messages_sha256": hashlib.sha256(
                    json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
                ).hexdigest(),
                "roles": [m["role"] for m in messages],
                "reported": total,
                "raw": raw,
            }
            if len(messages) == 1:
                details[q]["reconstructed_single_user"] = counters[
                    "gemini-4-argon"
                ].user_message(messages[0]["content"])["tokens"]
    for name in candidates:
        by_shape = {}
        for n in (1, 2):
            group = [(q, r) for q, r in details.items() if len(r["roles"]) == n]
            anchor, first = group[0]
            frame = first["reported"] - first["raw"][name]
            errors = [r["raw"][name] + frame - r["reported"] for _, r in group[1:]]
            by_shape[str(n)] = {
                "anchor": anchor,
                "offset": frame,
                "other_prompts": len(errors),
                "exact": errors.count(0),
                "total_absolute_error": sum(map(abs, errors)),
                "max_absolute_error": max(map(abs, errors)),
            }
        metrics[name] = by_shape
    return details, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archives", "cache", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    data = load_source(args.archives / FILE, f"{RELEASE}/{FILE}", args.fetch)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected resampling archive digest")
    raw = subprocess.check_output(["zstd", "-dc"], input=data)
    routes = {}
    response_ids = set()
    common = None
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        for model in MODELS:
            for provider in PROVIDERS:
                rows, stats = receipts(archive, model, provider, response_ids)
                if common is not None and common != rows:
                    raise ValueError(
                        f"Different requests or totals for {model} {provider}"
                    )
                common = rows
                routes[f"{model}/{provider}"] = stats
    details, metrics = score(common, args.cache)
    # Compare an independently published reading corpus to the cross-route result.
    reading = json.loads((ROOT / "docs/evidence/reading-prompt-results.json").read_bytes())
    replication = {}
    for lang, section in reading["languages"].items():
        observations = [
            section["routes"]["google_gemini-4-" + m]["reported"] for m in MODELS
        ]
        groups = list(zip(*observations, strict=True))
        replication[lang] = {
            "questions": len(groups),
            "all_four_equal": sum(len(set(usage)) == 1 for usage in groups),
        }
    report = {
        "archive": FILE,
        "sha256": DIGEST,
        "routes": routes,
        "distinct_metered_responses": len(response_ids),
        "identical_challenges_on_all_routes": len(common),
        "challenges": details,
        "anchored_raw_counts": metrics,
        "reading_replication": replication,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
