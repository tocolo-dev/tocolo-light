"""Replay public Sonar receipts and compare two family estimates with their local references."""

import argparse
import hashlib
import json
import re
import string
from contextlib import ExitStack
from pathlib import Path

import sentencepiece
from compare_proxies import FIXTURES, ROOT, Counter, read
from score_hosted_probes import diagnostic_texts, load_source
from tokenizers import Tokenizer

GEMINI = "gemini-3.1-flash-live-preview"
DEEP = "sonar-deep-research"
PRO = "sonar-reasoning-pro"
R1 = "deepseek-ai/DeepSeek-R1"
LLAMA = "meta-llama/Llama-3.3-70B-Instruct"
POSTMAN = (
    "https://www.postman.com/ai-on-postman/perplexity/documentation/w7cqeup/perplexity"
)
FORUM = "https://community.perplexity.ai"
POSTS = {
    (468, 1): "86df66405e7fa0dc7f7a0ec751356401d946b7a0638f34f5d90123f0f1094e92",
    (199, 2): "d74bfe12599313568f6fe434ef89269a60e5f87e21adb85b5b218713cb5e2472",
    (3555, 1): "cef5c815bae7e6f5eb6652fa015a2a8b74bca9106739ddfd3408122352b83d2d",
}


def forum(args, topic, post):
    raw = load_source(
        args.sources / f"forum-{topic}-{post}.md",
        f"{FORUM}/raw/{topic}/{post}",
        args.fetch,
    )
    if hashlib.sha256(raw).hexdigest() != POSTS[topic, post]:
        raise ValueError(f"Changed public post {topic}/{post}")
    text = raw.decode()
    if topic == 468:
        (block,) = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
        trace = json.loads(block)
        request = {
            "model": trace["requestPayload.model"],
            "messages": json.loads(trace["requestPayload.messages"]),
        }
        usage = {
            k.removeprefix("response.usage."): v
            for k, v in trace.items()
            if k.startswith("response.usage.")
        }
        if any(trace["usage." + k] != v for k, v in usage.items()):
            raise ValueError("Inconsistent trace usage")
        response = {
            "model": trace["response.model"],
            "id": trace["response.id"],
            "usage": usage,
            "choices": json.loads(trace["response.choices"]),
        }
    elif topic == 199:
        request, response = [
            json.loads(b) for b in re.findall(r"```\n(.*?)```", text, re.DOTALL)
        ]
    else:
        # The Discourse composer escaped Markdown punctuation in this unfenced JSON.
        text = re.sub(r"\\([" + re.escape(string.punctuation) + "])", r"\1", text)
        request = json.JSONDecoder().raw_decode(
            text.split("Reuqest payload:", 1)[1].lstrip()
        )[0]
        response = json.loads(text.split("API esponse as below:", 1)[1])
    model = DEEP if topic == 468 else PRO
    if request["model"] != model or response["model"] != model:
        raise ValueError("Changed Sonar route")
    fields = []
    for message in request["messages"]:
        content = message["content"]
        if isinstance(content, str):
            fields.append(content)
        else:
            for part in content:
                if part["type"] != "text":
                    raise ValueError("Unexpected modality")
                fields.append(part["text"])
    return f"{FORUM}/t/{topic}/{post}", fields, response


def postman(args):
    # Postman's public page renders in JavaScript. Reader returns the published blocks as Markdown.
    raw = load_source(
        args.sources / "postman-jina", "https://r.jina.ai/" + POSTMAN, args.fetch
    )
    for block in re.findall(r"```[^\n]*\n(.*?)```", raw.decode(), re.DOTALL):
        if '"ad3e0e9f-d7fd-4b99-a310-a26ecadd2dff"' in block:
            response = json.loads(block)
            text = response["choices"][0]["message"]["content"]
            if (
                response["model"] != PRO
                or response["usage"]["completion_tokens"] != 460
                or hashlib.sha256(text.encode()).hexdigest()
                != "961dcfccf11d78c0986eb99c6fd3b99fb747f9b9343283113266380265437caa"
            ):
                raise ValueError("Changed Postman response")
            # The public example leaves the question as a template variable.
            return POSTMAN, None, response
    raise ValueError("Missing Postman response")


def score(counters, source, inputs, response):
    (choice,) = response["choices"]
    usage = response["usage"]
    if usage["prompt_tokens"] + usage["completion_tokens"] != usage["total_tokens"]:
        raise ValueError("Inconsistent reported token total")
    row = {
        "source": source,
        "model": response["model"],
        "response_id": response["id"],
        "finish_reason": choice["finish_reason"],
        "request_content_available": inputs is not None,
        "reported": {
            k: usage[k]
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")
            if k in usage
        },
        "candidates": {},
    }
    for name, counter in counters.items():
        record = {
            "raw_message_content": counter.text(choice["message"]["content"])["tokens"]
        }
        if inputs is not None:
            record["raw_request_fields"] = [counter.text(t)["tokens"] for t in inputs]
        row["candidates"][name] = record
    return row


def compare_references(args, counters):
    pins = read(ROOT / "data/artifacts.json")
    gemma = sentencepiece.SentencePieceProcessor(
        model_file=str(args.cache / pins["google/gemma_pytorch"]["sha256"])
    )
    r1 = Tokenizer.from_file(str(args.cache / pins[R1]["sha256"]))
    r1.no_truncation()
    r1.no_padding()
    sets = {
        name: [r["text"] for r in read(FIXTURES / (name + ".json"))]
        for name in ("common_prompts", "tokenizer_edges")
    }
    sets["diagnostics"] = list(
        diagnostic_texts(
            args.diagnostics, read(FIXTURES / "hosted_probe_sources.json"), args.fetch
        ).values()
    )
    report = {}
    for name, reference in (
        (GEMINI, lambda t: len(gemma.encode(t))),
        (DEEP, lambda t: len(r1.encode(t, add_special_tokens=False).ids)),
    ):
        row = {}
        for corpus, texts in sets.items():
            counts = [counters[name].text(t)["tokens"] for t in texts]
            if counts != [reference(t) for t in texts]:
                raise ValueError(
                    f"Independent candidate implementation mismatch for {name} on {corpus}"
                )
            row[corpus] = {
                "checked": len(texts),
                "changed_from_generic": sum(
                    n != counters["gpt-4o"].text(t)["tokens"]
                    for n, t in zip(counts, texts, strict=True)
                ),
            }
        report[name] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "diagnostics", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        counters = {
            m: stack.enter_context(Counter(m, cache=args.cache))
            for m in (GEMINI, DEEP, R1, LLAMA, "gpt-4o")
        }
        for model in counters:
            if "missing_asset" in counters[model].text("")["method"]:
                raise ValueError(f"Missing tokenizer for {model}")
        candidates = {name: counters[name] for name in ("gpt-4o", R1, LLAMA)}
        records = [score(candidates, *forum(args, *p)) for p in POSTS]
        records.append(score(candidates, *postman(args)))
        report = {
            "candidate_implementation_checks": compare_references(args, counters),
            "archived_usage": records,
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
