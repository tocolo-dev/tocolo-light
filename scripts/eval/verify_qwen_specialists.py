"""Verify Qwen Omni artifacts, translation stream boundaries and a VL request."""

import argparse
import base64
import json
from pathlib import Path

import tiktoken
from compare_proxies import ROOT, read
from jinja2.sandbox import ImmutableSandboxedEnvironment
from score_hosted_probes import load_source
from score_qwen_character import CodeBlocks, objects, verify
from score_sdk_recordings import PREFIX, REV, git
from tokenizers import Tokenizer

OMNI = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OMNI_REV = "26291f793822fb6be9555850f06dfe95f2d7e695"
CONVERSION = "Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound"
VL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
MT_URL = "https://help.aliyun.com/zh/model-studio/qwen-mt-api"


def asset(args, name):
    digest = read(ROOT / "data/artifacts.json")[name]["sha256"]
    data = (args.cache / digest).read_bytes()
    verify(data, digest)
    return data


def omni(args):
    url = f"https://huggingface.co/{OMNI}/resolve/{OMNI_REV}/"
    components = {}
    for filename, digest in {
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "tokenizer_config.json": "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670",
    }.items():
        data = load_source(args.sources / filename, url + filename, args.fetch)
        verify(data, digest)
        components[filename] = data
    converted = json.loads(asset(args, CONVERSION))
    base = json.loads(asset(args, "Qwen/Qwen3-8B"))
    vocab = json.loads(components["vocab.json"])
    merges = [line.split() for line in components["merges.txt"].decode().splitlines()]
    extra = json.loads(components["tokenizer_config.json"])["added_tokens_decoder"]
    if (
        vocab != converted["model"]["vocab"]
        or merges != converted["model"]["merges"]
        or extra
        != {
            str(t["id"]): {k: v for k, v in t.items() if k != "id"}
            for t in converted["added_tokens"]
        }
    ):
        raise ValueError("Omni tokenizer components differ")
    # ByteLevel trim_offsets only controls returned offsets.
    old, new = (d["pre_tokenizer"]["pretokenizers"] for d in (base, converted))
    if (
        converted["normalizer"] != base["normalizer"]
        or old[0] != new[0]
        or {k: v for k, v in old[1].items() if k != "trim_offsets"}
        != {k: v for k, v in new[1].items() if k != "trim_offsets"}
    ):
        raise ValueError("Unexpected Qwen pre-tokenization rules")
    return {
        "source": url,
        "serialization": CONVERSION,
        "ordinary_ids_verified": len(vocab),
        "ordered_merges_verified": len(merges),
        "added_token_definitions_verified": len(extra),
    }


def translations(args):
    blocks = CodeBlocks()
    blocks.feed(
        load_source(args.sources / "translation.html", MT_URL, args.fetch).decode()
    )
    examples = blocks.blocks[12:15]
    verify(
        json.dumps(examples, ensure_ascii=False, separators=(",", ":")).encode(),
        "99e13a4f0eb0f1fb25f19dd02d8e5092d0f62d0c8ac40fa8d3cfa9e659cf120e",
    )
    qwen = Tokenizer.from_buffer(asset(args, "Qwen/Qwen3-8B"))
    generic = tiktoken.get_encoding("o200k_base")
    rows = []
    for block in examples:
        events = list(objects(block))
        final = events[-1]
        raw_chunks = []
        if len(events) == 1:
            text = final["choices"][0]["message"]["content"]
        else:
            fragments = [
                choice["delta"]["content"]
                for e in events
                for choice in e["choices"]
                if choice["delta"].get("content")
            ]
            if final["model"] == "qwen-mt-plus":
                text = fragments[-1]
                previous = ""
                for f in fragments:
                    if not f.startswith(previous):
                        raise ValueError("Unexpected cumulative stream")
                    if f != previous:
                        raw_chunks.append(f[len(previous) :])
                    previous = f
            else:
                raw_chunks = fragments
                text = "".join(fragments)
        qi = qwen.encode(text, add_special_tokens=False).ids
        gi = generic.encode_ordinary(text)
        row = {
            "model": final["model"],
            "completion_reported": final["usage"]["completion_tokens"],
            "qwen_raw": len(qi),
            "generic_raw": len(gi),
        }
        if raw_chunks:
            row.update(
                fragments=len(raw_chunks),
                qwen_boundaries_match=raw_chunks == [qwen.decode([t]) for t in qi],
                generic_boundaries_match=raw_chunks
                == [generic.decode([t]) for t in gi],
            )
        rows.append(row)
    return {"source": MT_URL, "records": rows}


def vl(args):
    pin = read(ROOT / "data/artifacts.json")[VL]
    url = f"https://huggingface.co/{VL}/resolve/{pin['revision']}/chat_template.json"
    blob = load_source(args.sources / "vl-template.json", url, args.fetch)
    verify(blob, "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce")
    path = PREFIX + "zenmux/qwen_qwen3_vl_plus/basic.json"
    wire = json.loads(git(args.repo, "show", f"{REV}:{path}"))
    req = json.loads(base64.b64decode(wire["request"]["body"]["b64"], validate=True))
    resp = wire["response"]["body"]
    if resp["model"] != "qwen/qwen3-vl-plus" or req["model"] != resp["model"]:
        raise ValueError("Unexpected VL route")
    template = ImmutableSandboxedEnvironment().from_string(
        json.loads(blob)["chat_template"]
    )
    full = template.render(messages=req["messages"], add_generation_prompt=True)
    tokenizer = Tokenizer.from_buffer(asset(args, VL))
    return {
        "source": f"https://github.com/agentjido/req_llm/blob/{REV}/{path}",
        "template": url,
        "input_template_count": len(
            tokenizer.encode(full, add_special_tokens=False).ids
        ),
        "input_reported": resp["usage"]["prompt_tokens"],
        "output_raw": len(
            tokenizer.encode(
                resp["choices"][0]["message"]["content"], add_special_tokens=False
            ).ids
        ),
        "output_reported": resp["usage"]["completion_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            {"omni": omni(args), "translation": translations(args), "vl": vl(args)},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
