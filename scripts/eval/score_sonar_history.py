"""Replay archived Perplexity Sonar Reasoning Pro usage, including streamed responses."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import yaml
from compare_proxies import Counter
from score_hosted_probes import load_source
from score_nova2_recordings import CassetteLoader, body
from score_sdk_recordings import git

ROOT_REV = "883e366ef5ba606d29bc3fe087ed848b69be602c"
MODEL = "sonar-reasoning-pro"
PATHSPEC = ":(glob)**/*sonar-reasoning-pro*"
CANDIDATES = (
    "gpt-4o",
    "gpt-4",
    "deepseek-ai/DeepSeek-R1",
    "meta-llama/Llama-3.3-70B-Instruct",
    MODEL,
)
URL = "https://api.perplexity.ai/chat/completions"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def sources(repo):
    # A shallow clone would silently produce an incomplete history.
    if git(repo, "rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("The Sonar scorer requires full RubyLLM commit history")
    entries = {}
    revs = (
        git(repo, "log", "--format=%H", ROOT_REV, "--", PATHSPEC).decode().splitlines()
    )
    for rev in revs:
        tree = git(repo, "ls-tree", "-r", rev, "spec/fixtures/vcr_cassettes").decode()
        for line in tree.splitlines():
            meta, path = line.split("\t")
            if MODEL in path and path.endswith(".yml"):
                entries.setdefault(meta.split()[-1], (rev, path))
    if len(entries) != 66:
        raise ValueError("Incomplete Sonar recording history")
    return entries


def response(item, stream):
    raw = body(item["response"]["body"])
    if not stream:
        return json.loads(raw)
    packets = [
        json.loads(line[6:])
        for line in raw.splitlines()
        if line.startswith(b"data: ") and line[6:] != b"[DONE]"
    ]
    final = packets[-1]
    text = "".join(p["choices"][0]["delta"].get("content", "") for p in packets)
    if (
        any(p["id"] != final["id"] for p in packets)
        or text != final["choices"][0]["message"]["content"]
    ):
        raise ValueError("Incomplete or inconsistent stream")
    return final


def records(args, entries):
    receipts = {}
    interactions = 0
    for oid, (rev, path) in entries.items():
        url = f"https://raw.githubusercontent.com/crmne/ruby_llm/{rev}/{path}"
        data = load_source(args.sources / oid, url, args.fetch)
        if (
            hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            != oid
        ):
            raise ValueError(f"Wrong Git blob for {url}")
        for item in yaml.load(data, Loader=CassetteLoader)["http_interactions"]:
            req = item["request"]
            if req["uri"] != URL or item["response"]["status"]["code"] != 200:
                raise ValueError("Unexpected endpoint or unsuccessful response")
            payload = json.loads(body(req["body"]))
            result = response(item, payload["stream"])
            (choice,) = result["choices"]
            usage = result["usage"]
            if (
                payload["model"] != MODEL
                or result["model"] != MODEL
                or choice["finish_reason"] != "stop"
                or choice["message"]["role"] != "assistant"
                or usage["total_tokens"]
                != usage["prompt_tokens"] + usage["completion_tokens"]
            ):
                raise ValueError("Unrecognized Perplexity response")
            messages = payload["messages"]
            roles = [m["role"] for m in messages]
            if roles not in (["user"], ["user", "assistant", "user"]):
                raise ValueError("Unrecognized message sequence")
            if any(not isinstance(m.get("content"), str) for m in messages):
                raise ValueError("Unexpected non-text attachment")
            if any(
                set(m)
                not in (
                    {"role", "content"},
                    {"role", "content", "reasoning", "reasoning_content"},
                )
                for m in messages
            ):
                raise ValueError("Unrecognized message fields")
            observations = (
                messages,
                usage["prompt_tokens"],
                choice["message"]["content"],
                usage["completion_tokens"],
            )
            rid = result["id"]
            if rid in receipts and observations != receipts[rid][0]:
                raise ValueError(f"Conflicting receipt {rid}")
            receipts.setdefault(rid, (observations, oid, item["recorded_at"]))
            interactions += 1
    return receipts, interactions


def score(rows, counts):
    signed = [
        sum(counts[digest(text)] for text in texts) - expected
        for texts, expected in rows
    ]
    return {
        "n": len(signed),
        "matches": signed.count(0),
        "absolute_error_sum": sum(map(abs, signed)),
        "largest_error": max(map(abs, signed), default=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "cache", "sources", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    entries = sources(args.repo)
    receipts, interactions = records(args, entries)
    strata = defaultdict(set)
    used = {}
    by_id = {}
    for rid, ((messages, n, text, m), oid, date) in sorted(receipts.items()):
        fields = tuple(x["content"] for x in messages)
        kind = (
            "single_user"
            if len(fields) == 1
            else (
                "followup_with_reasoning_fields"
                if any("reasoning" in x for x in messages)
                else "plain_followup"
            )
        )
        strata[kind].add((fields, n))
        output_kind = (
            "reply_with_think_markup"
            if "<think>" in text
            else "reply_without_think_markup"
        )
        strata[output_kind].add(((text,), m))
        for field in (*fields, text):
            used[digest(field)] = field
        by_id[rid] = {
            "source_blob": oid,
            "recorded_at": str(date),
            "input_group": kind,
            "input_fields_sha256": [digest(t) for t in fields],
            "input_tokens": n,
            "output_group": output_kind,
            "reply_sha256": digest(text),
            "completion_tokens": m,
        }
    report = {
        "model": MODEL,
        "history_through": ROOT_REV,
        "interactions": interactions,
        "sources": {
            oid: f"https://github.com/crmne/ruby_llm/blob/{rev}/{path}"
            for oid, (rev, path) in sorted(entries.items())
        },
        "receipts": by_id,
        "scores": {},
        "content_counts": {},
    }
    for model in CANDIDATES:
        with Counter(model, cache=args.cache) as c:
            if "missing_asset" in c.text("")["method"]:
                raise ValueError(f"Missing tokenizer for {model}")
            counts = {k: c.text(t)["tokens"] for k, t in sorted(used.items())}
            report["content_counts"][model] = counts
            report["scores"][model] = {
                kind: score(rows, counts) for kind, rows in sorted(strata.items())
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
