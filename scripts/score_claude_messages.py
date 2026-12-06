"""Replay absolute Claude Messages input counts without making inference requests."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from score_hosted_probes import load_source
from score_public_usage import Counter
from score_reading_prompts import scores
from score_responses import blob

CATALOG = "d249ca92b72d010e182c746768489e7ac5e0edd6"
COMPARE = "c66f57da4ba4f9980d3002a30a448fa6fac8e143"
CTOK = "07b303129759284e2cc13369453b69aeb569a278"
TOKWC_SHA = "c672ec037e3962ba054d2e82edb9fe1109369543fa31ffc4f82b527bb352173c"


GATEWAY_FILES = {
    "claude-fable-5.1": "8fa949ed2119cac4b083257b91a92dcd337f7d0489cd28b4e03415a3aa61d9fe",
    "claude-fable-5.2": "e12d09cd1481e24212068512d44384ba380f7792538f0c30d72ef5229a40be13",
    "claude-fable-5": "891595a546400568aebdc8c2775f95a2e8032f6042534dfbe523860a37d9f0a7",
    "claude-haiku-4.5": "4c9fde7de005a6662b2407ae3f853b7d2fa95705ee7f9cd0e1799075a4c5302a",
    "claude-haiku-5.5": "cac65d833324357f3c6f74da89c8f741cce04ccb0b41dcf4491c505b741f0fb3",
    "claude-opus-4.5": "59ae572bcf9e19544386dca3470e7cec9ea65c1e08a163e6a4dfa63814f85aa0",
    "claude-opus-4.6": "66671b1fb1db83d482852b2e9e0619dc63396d5557b8006076fa86090c96bed4",
    "claude-opus-4.7": "5992384c9205bbcda45e037635475b7ca9eb3684a747c0407b3d2e9811aba53c",
    "claude-opus-4.8": "a9e565515e085b6a2fae554f5ce27272f94128570d08317911ffb1f3831c4fb5",
    "claude-opus-5.5": "6da14896c94485b349840f5ac22b8514e02ca38e87b2b6f4e8acb18d7253bd65",
    "claude-opus-5": "ad93db99560af97cef58be5b3409765b466710084311ea3a764675f156864da1",
    "claude-sonnet-4.5": "8dab485570953f844f260ed35d15c20d1ae5f327322a088f5d28087990367c79",
    "claude-sonnet-4.6": "56d83b987997d0da38bfc99d985389e4deb34a8c2fd83abdbb0ccff1005f14d2",
    "claude-sonnet-5.5": "d2460709ef5ef39eef1bb412f0c4f3217e6812ea72349c1761f02ab08383e43b",
    "claude-sonnet-5": "630cde4c4638edcf13fe92177f3f129a45e7afd2f95756f977174db776a5ba6d",
}


def gateway(sources, fetch, paired):
    seen = set()
    for slug, digest in GATEWAY_FILES.items():
        alias = slug.replace(".", "-")
        filename = f"anthropic-{slug}.json"
        url = f"https://raw.githubusercontent.com/cloudflare/cloudflare-docs/{CATALOG}/src/content/catalog-models/{filename}"
        data = load_source(sources / filename, url, fetch)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Changed receipt file {filename}")
        payload = json.loads(data)
        if payload["model_id"] != f"anthropic/{slug}":
            raise ValueError(f"Unexpected model in {filename}")
        for example in payload["examples"]:
            response = example.get("raw_response")
            if not response:
                continue
            if isinstance(response, list):
                if (
                    response[0]["type"] != "message_start"
                    or response[-1]["type"] != "message_stop"
                ):
                    raise ValueError(f"Incomplete stream for {alias}")
                response = response[0]["message"]
            request = example["input"]
            rid, served = response["id"], response["model"]
            if rid in seen or not (
                alias == served
                or (
                    served.startswith(alias + "-")
                    and len(served.rsplit("-", 1)[1]) == 8
                    and served.rsplit("-", 1)[1].isdigit()
                )
            ):
                raise ValueError(f"Unexpected or duplicate receipt {rid}")
            seen.add(rid)
            messages = request["messages"]
            usage = response["usage"]
            key = hashlib.sha256(
                json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
            ).hexdigest()
            if alias in paired[key]:
                raise ValueError(f"Repeated request on {alias}")
            paired[key][alias] = {
                "input_tokens": sum(
                    usage.get(k, 0)
                    for k in (
                        "input_tokens",
                        "cache_creation_input_tokens",
                        "cache_read_input_tokens",
                    )
                ),
                "response_id": rid,
            }
            if (
                set(request)
                - {
                    "messages",
                    "max_tokens",
                    "stream",
                    "temperature",
                    "thinking",
                    "output_config",
                }
                or len(messages) != 1
            ):
                continue
            message = messages[0]
            if message["role"] != "user" or not isinstance(message["content"], str):
                continue
            if any(
                usage.get(k)
                for k in ("cache_read_input_tokens", "cache_creation_input_tokens")
            ):
                raise ValueError("Unexpected cached portion on plain request")
            # Thinking and output options are retained as metadata on the source receipt.
            yield "cloudflare", alias, message["content"], usage["input_tokens"], rid
            if alias != served:
                yield (
                    "cloudflare_dated_alias",
                    served,
                    message["content"],
                    usage["input_tokens"],
                    rid,
                )


def recorded_counts(args, paired):
    yield from gateway(args.sources, args.fetch, paired)
    report = json.loads(
        blob(args.compare, COMPARE, "results/verification-counts-only-2026-10-12.json")
    )
    for row in report["cases"]:
        text = blob(args.compare, COMPARE, "fixtures/" + row["case"]).decode()
        data = row["controlled_text"]
        if len(text.encode()) != data["bytes_utf8"]:
            raise ValueError(f"Changed fixture: {row['case']}")
        for model, count in data["counts"].items():
            if model.startswith("claude-") and count["error"] is None:
                yield "common_31", model, text, count["tokens"], row["case"]
    for suite, key in (("rosetta_holdout", "id"), ("multipl_e", "lang")):
        prefix = "tests/fixtures/" + suite
        archive = gzip.decompress(blob(args.ctok, CTOK, prefix + ".jsonl.gz"))
        counts = json.loads(blob(args.ctok, CTOK, prefix + "_counts.json"))
        for line in archive.splitlines():
            row = json.loads(line)
            for info in counts.values():
                yield (
                    suite,
                    info["model"],
                    row["text"],
                    info["counts"][row[key]],
                    row[key],
                )
    data = args.tokwc.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKWC_SHA:
        raise ValueError("Use the claude_api.jsonl fixture from tokwc 0.1.0")
    for line in data.splitlines():
        row = json.loads(line)
        for model, n in row["counts"].items():
            yield "tokwc_development", model, row["text"], n, row["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "compare", "ctok", "tokwc", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    groups = defaultdict(lambda: defaultdict(list))
    gateways = []
    paired = defaultdict(dict)
    with ExitStack() as stack:
        counters = {}
        for suite, model, text, observed, identifier in recorded_counts(args, paired):
            if type(observed) is not int or observed <= 0:
                raise ValueError("Invalid count on receipt")
            if model not in counters:
                counters[model] = stack.enter_context(Counter(model))
            counter = counters[model]
            local = counter.user_message(text)
            if local["quality"] != "estimate" or not local["method"].startswith(
                "single_user:anthropic_messages:"
            ):
                raise ValueError(f"Wrong method for {model}")
            groups[suite][model].append((local["tokens"], observed))
            if suite == "cloudflare":
                gateways.append(
                    {
                        "model": model,
                        "id": identifier,
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "raw": counter.text(text)["tokens"],
                        "local": local["tokens"],
                        "reported": observed,
                    }
                )
    summary = {
        suite: {m: scores(*zip(*rows, strict=True)) for m, rows in models.items()}
        for suite, models in groups.items()
    }
    args.output.write_text(
        json.dumps(
            {
                "catalog_revision": CATALOG,
                "compare_revision": COMPARE,
                "ctok_revision": CTOK,
                "tokwc_sha256": TOKWC_SHA,
                "suites": summary,
                "gateway_receipts": gateways,
                "paired_gateway_requests": {
                    k: v for k, v in paired.items() if len(v) > 1
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
