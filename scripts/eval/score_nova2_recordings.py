"""Compare raw-text estimates with pinned public RubyLLM Bedrock recordings."""

import argparse
import base64
import copy
import hashlib
import json
import re
from collections import defaultdict
from contextlib import ExitStack
from itertools import accumulate, combinations
from pathlib import Path
from statistics import median_low

import tiktoken
import yaml
from compare_proxies import ROOT, Counter, read
from score_hosted_probes import FIXTURES, diagnostic_texts, load_source
from score_sdk_recordings import git
from tokenizers import Tokenizer

# Candidate selection used the latest snapshot and public diagnostics. Earlier
# revisions supply different responses to many of the same SDK test prompts.
REVISIONS = (
    "a450bbe4496420904f192004f2b533cc6a93cf0f",
    "1e5679abbe4811e04d403f41be6f6d0f724a02cc",
    "a40182daea7d370ce7837436a29e22aabd5467f2",
    "883e366ef5ba606d29bc3fe087ed848b69be602c",
    "b44bb93c685309fe344a1646134b715da00e3f76",
    "ac4d5d722b3b98d68a611f56027c4f23c7cac997",
    "6278a0500df8c175c16673235d9032a00cc12c1f",
)
PREFIX = "spec/fixtures/vcr_cassettes"
CANDIDATE = "command-a-plus-05-2026"
ROUTE = "amazon.nova-2-lite-v1:0"
PLACEHOLDER = re.compile(r"<[A-Z_]{3,}>|\[FILTERED\]")


class CassetteLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


CassetteLoader.add_constructor("!binary", CassetteLoader.construct_yaml_binary)


def body(record):
    if "base64_string" in record:
        return base64.b64decode(record["base64_string"])
    data = record["string"]
    return data.encode() if isinstance(data, str) else data


def cassettes(args):
    seen = set()
    for rev in REVISIONS:
        tree = git(args.repo, "ls-tree", "-r", rev, PREFIX).decode()
        for row in tree.splitlines():
            meta, path = row.split("\t")
            oid = meta.split()[-1]
            if oid in seen or "nova-2-lite" not in path or not path.endswith(".yml"):
                continue
            seen.add(oid)
            raw = load_source(
                args.sources / oid,
                f"https://raw.githubusercontent.com/crmne/ruby_llm/{rev}/{path}",
                args.fetch,
            )
            if (
                hashlib.sha1(
                    b"blob " + str(len(raw)).encode() + b"\0" + raw
                ).hexdigest()
                != oid
            ):
                raise ValueError(f"Source blob differs from pinned tree at {path}")
            yield rev, yaml.load(raw, Loader=CassetteLoader)["http_interactions"]


def stream_blocks(raw):
    # Other recording studies reuse the YAML helpers without reading AWS streams.
    from botocore.eventstream import EventStreamBuffer

    buf = EventStreamBuffer()
    buf.add_data(raw)
    parts = defaultdict(list)
    stop = False
    usage = None
    for event in buf:
        tag = event.headers.get(":event-type")
        packet = json.loads(event.payload)
        if tag == "contentBlockDelta" and set(packet["delta"]) == {"text"} and (text := packet["delta"]["text"]):
            parts[packet["contentBlockIndex"]].append(text)
        if tag == "messageStop":
            stop = packet.get("stopReason") == "end_turn"
        if tag == "metadata":
            usage = packet.get("usage")
    if stop and usage:
        yield from parts.values()


def record_input_variants(request, usage, groups):
    # Preserve system, tools, block order, role, and every other input byte
    # as parsed by the service. Vary exactly one plain text block.
    for mi, message in enumerate(request.get("messages", [])):
        for bi, block in enumerate(message.get("content", [])):
            if (
                set(block) != {"text"}
                or not block["text"]
                or PLACEHOLDER.search(block["text"])
            ):
                continue
            shape = copy.deepcopy(request)
            shape["messages"][mi]["content"][bi] = None
            key = hashlib.sha256(
                json.dumps(shape, sort_keys=True, ensure_ascii=False).encode()
            ).digest()
            groups[key][block["text"]].add(usage["inputTokens"])


def input_deltas(groups, counters):
    observations = defaultdict(set)
    for group in groups.values():
        valid = sorted(t for t, values in group.items() if len(values) == 1)
        for a, b in combinations(valid, 2):
            delta = next(iter(group[b])) - next(iter(group[a]))
            observations[(a, b)].add(delta)
    good = {pair: next(iter(ns)) for pair, ns in observations.items() if len(ns) == 1}

    # Select disjoint text pairs in deterministic hash order so a group with
    # many variants does not contribute quadratically many comparisons.
    def order(pair):
        return hashlib.sha256(json.dumps(pair, ensure_ascii=False).encode()).digest()

    used = set()
    pairs = []
    for a, b in sorted(good, key=order):
        if a not in used and b not in used:
            used.update([a, b])
            pairs.append((a, b))
    scores = {}
    for model, c in counters.items():
        errors = [
            c.text(b)["tokens"] - c.text(a)["tokens"] - good[a, b] for a, b in pairs
        ]
        scores[model] = {
            "matches": errors.count(0),
            "absolute_error_sum": sum(map(abs, errors)),
            "largest_error": max(map(abs, errors), default=0),
        }
    return {
        "nonconflicting_pairs": len(good),
        "disjoint_pairs": len(pairs),
        "scores": scores,
    }


def collect(args):
    examples = {key: defaultdict(set) for key in ("input", "reply", "boundaries")}
    latest = {key: defaultdict(set) for key in examples}
    groups = defaultdict(lambda: defaultdict(set))
    blobs = 0
    for rev, interactions in cassettes(args):
        blobs += 1

        def add(key, text, observations, rev=rev):
            if text and not PLACEHOLDER.search(text):
                examples[key][text].update(observations)
                if rev == REVISIONS[0]:
                    latest[key][text].update(observations)

        for item in interactions:
            req, res = item["request"], item["response"]
            if res["status"]["code"] != 200 or not re.search(
                r"/(?:us\.)?amazon\.nova-2-lite-v1(?::|%3A)0/converse(?:-stream)?$",
                req["uri"],
                re.IGNORECASE,
            ):
                continue
            fmt = res["headers"].get("Content-Type", [])
            if any("eventstream" in mime for mime in fmt):
                for parts in stream_blocks(body(res["body"])):
                    if len(parts) > 1:
                        add(
                            "boundaries",
                            "".join(parts),
                            list(accumulate(len(p.encode()) for p in parts))[:-1],
                        )
                continue
            if "application/json" not in fmt:
                continue
            response = json.loads(body(res["body"]))
            if not (usage := response.get("usage")):
                continue
            q = json.loads(body(req["body"]))
            record_input_variants(q, usage, groups)
            ms = q.get("messages", [])
            if (
                set(q) <= {"messages", "inferenceConfig"}
                and len(ms) == 1
                and ms[0]["role"] == "user"
                and len(ms[0]["content"]) == 1
                and set(ms[0]["content"][0]) == {"text"}
            ):
                add("input", ms[0]["content"][0]["text"], [usage["inputTokens"]])
            cs = response.get("output", {}).get("message", {}).get("content", [])
            if (
                len(cs) == 1
                and set(cs[0]) == {"text"}
                and response.get("stopReason") == "end_turn"
            ):
                add("reply", cs[0]["text"], [usage["outputTokens"]])
    return blobs, examples, latest, groups


def totals(examples, latest, counters):
    rows = {t: next(iter(ns)) for t, ns in examples.items() if len(ns) == 1}
    result = {"excluded_conflicting_texts": len(examples) - len(rows), "models": {}}
    for name, counter in counters.items():
        predicted = {t: counter.text(t)["tokens"] for t in rows}
        offset = median_low(sorted(rows[t] - predicted[t] for t in latest if t in rows))
        record = {"latest_median_offset": offset}
        for batch, cond in (("latest", True), ("older_unseen", False)):
            keys = sorted(t for t in rows if (t in latest) == cond)
            gaps = [predicted[t] + offset - rows[t] for t in keys]
            record[batch] = {
                "unique_texts": len(keys),
                "matches": gaps.count(0),
                "absolute_error_sum": sum(map(abs, gaps)),
                "absolute_error_without_offset": sum(
                    abs(predicted[t] - rows[t]) for t in keys
                ),
                "reported_tokens": sum(rows[t] for t in keys),
            }
        result["models"][name] = record
    return result


def boundaries(examples, latest, cache):
    pin = read(ROOT / "data/artifacts.json")["cohere-public/" + CANDIDATE]
    cohere = Tokenizer.from_file(str(cache / pin["sha256"]))
    cohere.no_truncation()
    cohere.no_padding()
    o200k = tiktoken.get_encoding("o200k_base")
    result = {}
    for label, cond in (("latest", True), ("older_unseen", False)):
        score = {
            "unique_texts": 0,
            "observed_boundaries": 0,
            "cohere_compatible": 0,
            "o200k_compatible": 0,
        }
        for text, observed in examples.items():
            if (text in latest) != cond:
                continue
            if cond:
                observed = latest[text]
            offsets = cohere.encode(text, add_special_tokens=False).offsets
            ends = {len(text[:end].encode()) for _, end in offsets[:-1]}
            tokens = o200k.decode_tokens_bytes(o200k.encode_ordinary(text))
            score["cohere_compatible"] += len(observed & ends)
            score["o200k_compatible"] += len(
                observed & set(accumulate(map(len, tokens)))
            )
            score["unique_texts"] += 1
            score["observed_boundaries"] += len(observed)
        result[label] = score
    return result


def common_prompts(args, deployed):
    pin = read(ROOT / "data/artifacts.json")["cohere-public/" + CANDIDATE]
    ref = Tokenizer.from_file(str(args.cache / pin["sha256"]))
    ref.no_padding()
    ref.no_truncation()
    suites = {
        name: [x["text"] for x in read(FIXTURES / (name + ".json"))]
        for name in ("common_prompts", "tokenizer_edges")
    }
    suites["diagnostics"] = list(
        diagnostic_texts(
            args.diagnostics, read(FIXTURES / "hosted_probe_sources.json"), args.fetch
        ).values()
    )
    for name, texts in suites.items():
        for text in texts:
            expected = len(ref.encode(text, add_special_tokens=False).ids)
            got = deployed.text(text)
            if got != {
                "tokens": expected,
                "quality": "estimate",
                "method": "partial:tokenizer.json:" + pin["sha256"],
            }:
                raise ValueError(
                    f"Nova 2 Lite failed installed candidate parity on {name}"
                )
    return {name: len(texts) for name, texts in suites.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "sources", "diagnostics", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    blobs, examples, latest, groups = collect(args)
    with ExitStack() as stack:
        counters = {
            name: stack.enter_context(Counter(name, cache=args.cache))
            for name in ("gpt-4o", CANDIDATE, "Amazon-FMR/Ergo")
        }
        if any("missing_asset" in c.text("")["method"] for c in counters.values()):
            raise ValueError("Missing tokenizer")
        result = {
            "source": "https://github.com/crmne/ruby_llm",
            "revisions": REVISIONS,
            "distinct_cassettes": blobs,
            "candidate_reference_matches": common_prompts(
                args, stack.enter_context(Counter(ROUTE, cache=args.cache))
            ),
            "input_differences": input_deltas(groups, counters),
            "input": totals(examples["input"], latest["input"], counters),
            "reply": totals(examples["reply"], latest["reply"], counters),
            "stream_boundaries": boundaries(
                examples["boundaries"], latest["boundaries"], args.cache
            ),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
