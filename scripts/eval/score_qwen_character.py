"""Check public Qwen Character vocabulary IDs, official examples and a Flash control."""

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import tiktoken
from compare_proxies import ROOT, Counter, read
from score_hosted_probes import load_source
from tokenizers import Tokenizer

ROLE_PAGE = "https://help.aliyun.com/zh/model-studio/role-play"
TABLE = "https://help-static-aliyun-doc.aliyuncs.com/file-manage-files/"
TABLES = {
    "zh": (
        "zh-CN/20250908/xtsxix/logit_bias_id%E6%98%A0%E5%B0%84%E8%A1%A8.json",
        "31b5b8bd3c432d6a8306bb37081e40637ff5a5b521c59afa2264ed70317b719a",
    ),
    "en": (
        "en-US/20260113/rjpuxq/logit_bias.json",
        "59aec8818011104aa10b2e1967c47242d75f96f8233d739a7ff772672d2861e4",
    ),
}
# Response blocks include two seeds and four blocks that sum usage across two choices.
REPLIES = (8, 17, 19, 21, 25, 28, 32, 40, 44, 48, 52, 64, 72)
# Only associate a request when the complete curl example immediately precedes its response.
REQUESTS = (7, 16, 20, 27, 31, 39, 43, 51, 63, 71)
EXAMPLES_SHA256 = "5a3708b346c7bf881a65102f3c88c82e01b2e5bb66afc5e10607eb5d312f9148"


class CodeBlocks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.blocks = []
        self.pre = False

    def handle_starttag(self, tag, attrs):
        if tag == "pre":
            self.pre = True
            self.blocks.append("")
        if tag == "br" and self.pre:
            self.blocks[-1] += "\n"

    def handle_data(self, data):
        if self.pre:
            self.blocks[-1] += data

    def handle_endtag(self, tag):
        if tag == "pre":
            self.pre = False


def objects(block):
    decoder = json.JSONDecoder()
    pos = 0
    while (start := block.find("{", pos)) >= 0:
        try:
            value, length = decoder.raw_decode(block[start:])
        except ValueError:
            pos = start + 1
            continue
        yield value
        pos = start + length


def verify(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Source changed. Expected SHA-256 {digest}")


def vocabulary(args):
    pins = read(ROOT / "data/artifacts.json")
    audit = {}
    for lang, (path, sha) in TABLES.items():
        data = load_source(
            args.sources / f"character-vocab-{lang}.json", TABLE + path, args.fetch
        )
        verify(data, sha)
        vocab = json.loads(data)
        if set(vocab) != {str(i) for i in range(151643)}:
            raise ValueError("Unexpected token ID set")
        matches = {}
        for name in ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"):
            sha256 = pins[name]["sha256"]
            asset = (args.cache / sha256).read_bytes()
            verify(asset, sha256)
            tokenizer = Tokenizer.from_buffer(asset)
            matches[name] = sum(
                tokenizer.decode([int(i)]) == text for i, text in vocab.items()
            )
        audit[lang] = {
            "source": TABLE + path,
            "sha256": sha,
            "ids": len(vocab),
            "strings_containing_replacement_character": sum(
                "�" in text for text in vocab.values()
            ),
            "decoded_id_matches": matches,
        }
    return audit


def counts(texts, counters):
    return {
        key: sum(counter.text(text)["tokens"] for text in texts)
        for key, counter in counters.items()
    }


def character_examples(args, counters):
    page = CodeBlocks()
    page.feed(
        load_source(args.sources / "zh-role-play.html", ROLE_PAGE, args.fetch).decode()
    )
    selected = [page.blocks[i] for i in sorted(set(REQUESTS + REPLIES))]
    verify(
        json.dumps(selected, ensure_ascii=False, separators=(",", ":")).encode(),
        EXAMPLES_SHA256,
    )
    outputs, inputs = [], []
    for i in REPLIES:
        responses = list(objects(page.blocks[i]))
        for response in responses:
            if response.get("model", "qwen-plus-character") != "qwen-plus-character":
                raise ValueError("Unexpected response model")
            choices = response.get("output", response)["choices"]
            texts = [c["message"]["content"] for c in choices]
            usage = response["usage"]
            outputs.append(
                {
                    "block": i,
                    "choices": len(choices),
                    "reported": usage.get(
                        "completion_tokens", usage.get("output_tokens")
                    ),
                    **counts(texts, counters),
                }
            )
        if i - 1 in REQUESTS:
            requests = [
                v
                for v in objects(page.blocks[i - 1])
                if v.get("model") == "qwen-plus-character"
            ]
            for req, res in zip(requests, responses, strict=True):
                msgs = req.get("input", req)["messages"]
                usage = res["usage"]
                inputs.append(
                    {
                        "block": i - 1,
                        "messages": len(msgs),
                        "reported_request": usage.get(
                            "prompt_tokens", usage.get("input_tokens")
                        ),
                        **counts([m["content"] for m in msgs], counters),
                    }
                )
    if len(outputs) != 15 or len(inputs) != 12:
        raise ValueError("Unexpected number of published examples")
    return {
        "source": ROLE_PAGE,
        "examples_sha256": EXAMPLES_SHA256,
        "reply_counts": outputs,
        "request_counts": inputs,
    }


def translation_streams(args):
    url = "https://help.aliyun.com/zh/model-studio/qwen-mt-api"
    page = CodeBlocks()
    page.feed(
        load_source(args.sources / "zh-qwen-mt-api.html", url, args.fetch).decode()
    )
    examples = page.blocks[12:15]
    verify(
        json.dumps(examples, ensure_ascii=False, separators=(",", ":")).encode(),
        "99e13a4f0eb0f1fb25f19dd02d8e5092d0f62d0c8ac40fa8d3cfa9e659cf120e",
    )
    pins = read(ROOT / "data/artifacts.json")
    candidates = {}
    for name in ("Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"):
        sha = pins[name]["sha256"]
        data = (args.cache / sha).read_bytes()
        verify(data, sha)
        candidates[name] = Tokenizer.from_buffer(data)
    baseline = tiktoken.get_encoding("o200k_base")
    results = {}
    for block in examples[1:]:
        chunks = [json.loads(line) for line in block.splitlines() if line.strip()]
        last = chunks[-1]
        name = last["model"]
        text = ""
        spans = []
        for chunk in chunks:
            if chunk["model"] != name or chunk["id"] != last["id"]:
                raise ValueError("Different request IDs in one stream")
            for choice in chunk["choices"]:
                content = choice["delta"].get("content") or ""
                if not content:
                    continue
                if name == "qwen-mt-plus":
                    if not content.startswith(text):
                        raise ValueError("Cumulative translation changed its prefix")
                    content = content[len(text) :]
                if content:
                    spans.append(content)
                    text += content
        if len(spans) != last["usage"]["completion_tokens"]:
            raise ValueError("Stream chunks and reported tokens have different lengths")
        tokens = {
            k: [enc.decode([i]) for i in enc.encode(text, add_special_tokens=False).ids]
            for k, enc in candidates.items()
        }
        tokens["o200k_base"] = [
            baseline.decode([i]) for i in baseline.encode_ordinary(text)
        ]
        results[name] = {
            "observed_nonempty_spans": len(spans),
            "reported_input": last["usage"]["prompt_tokens"],
            "reported_output": last["usage"]["completion_tokens"],
            "matches_all_span_boundaries": {
                k: parts == spans for k, parts in tokens.items()
            },
        }
    return {"source": url, "streams": results}


def flash_control(args):
    reports = {}
    for name, comment in (("qwen-flash", 6183404443), ("qwen-plus", 6183546218)):
        url = f"https://api.github.com/repos/belliedmonkey/belliedmonkey-translator/issues/comments/{comment}"
        record = json.loads(
            load_source(args.sources / f"flash-{comment}.json", url, args.fetch)
        )
        text = record["body"]
        match = re.search(r"prompt_tokens (\d+)，completion_tokens (\d+)", text)
        if (
            record["id"] != comment
            or not match
            or name not in text
            or "20/20" not in text
        ):
            raise ValueError(f"Unexpected comparison record for {name}")
        reports[name] = {
            "source": record["html_url"],
            "requests": 20,
            "published": record["created_at"],
            "sum_prompt_tokens": int(match[1]),
            "sum_completion_tokens": int(match[2]),
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    with (
        Counter("qwen-plus-character", cache=args.cache) as qwen,
        Counter("gpt-4o") as generic,
    ):
        if (
            read(ROOT / "data/artifacts.json")["Qwen/Qwen3-8B"]["sha256"]
            not in qwen.text("")["method"]
        ):
            raise ValueError("Missing expected Qwen tokenizer")
        examples = character_examples(
            args, {"candidate_raw": qwen, "generic_raw": generic}
        )
    report = {
        "vocabulary": vocabulary(args),
        "plus_character": examples,
        "flash_aggregate_control": flash_control(args),
        "translation_streams": translation_streams(args),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
