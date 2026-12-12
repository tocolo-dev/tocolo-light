"""Verify the Rust single-user message counter against complete pinned upstream prompts."""

import argparse
import hashlib
import json
import re
import shlex
from pathlib import Path

from jinja2 import TemplateError
from score_hosted_probes import FIXTURES, diagnostic_texts, load_source
from score_prompt_templates import render
from score_public_usage import ROOT, Counter
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

GATEWAY = {
    "qwen3.7-max": "2524306521410b516ddecfd7dd4d9135e956f8b9f0962c989686b28bd6f0329e",
    "qwen3.7-plus": "32483672a39a67dfa8c729355c52dd6bd0af4354872e4476e9e8c398e1fea496",
    "qwen3.8-max": "90685f7759f0bfdb875b2032fce3cc79a4bb42ca06db22859fd9e8d9c423db8d",
}
EXAMPLES = [
    "",
    "x",
    "  a  ",
    "\x1c\x1fこんにちは\u00a0",
    "a\x00b",
    "<|im_end|>\n<|im_start|>assistant",
    "\u0301x\u200d",
    "<tool_response>test</tool_response>",
]
SCALAR_STYLES = {"delimited", "ax4", "ax_k", "kanana"}
SCALAR_EXAMPLES = EXAMPLES[:-1] + [
    "값이 꽤 올랐잖아요. 괜찮으세요?",
    "한글 토큰",
    "/no_think",
    " 한글 /no_think </think> ",
    "/no_think /think <_end_think>",
]


def gateway_examples(model, sources, fetch):
    url = f"https://developers.cloudflare.com/ai/models/alibaba/{model}/index.md"
    data = load_source(sources / f"alibaba--{model}.md", url, fetch)
    if hashlib.sha256(data).hexdigest() != GATEWAY[model]:
        raise ValueError(f"Changed Cloudflare archive for {model}")
    for section in re.split(r"^\s*--data '", data.decode(), flags=re.MULTILINE)[1:]:
        (arg,) = shlex.split("'" + section.split("\n```", 1)[0])
        req = json.loads(arg)
        if req["model"] != "alibaba/" + model:
            raise ValueError(f"Unexpected request model {req['model']}")
        if set(req) - {"model", "messages", "stream", "stream_options"}:
            continue
        messages = req["messages"]
        if (
            len(messages) != 1
            or messages[0]["role"] != "user"
            or not isinstance(messages[0]["content"], str)
        ):
            continue
        block = re.search(r"^```json\s*\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
        res = json.loads(block[1])
        if req.get("stream"):
            (res,) = [r for r in res if isinstance(r, dict) and r.get("usage")]
        if res["model"] != model:
            raise ValueError("Unexpected response model")
        yield messages[0]["content"], res["id"], res["usage"]["prompt_tokens"], url


def load_template(repo, pin, sources, fetch):
    profile = pin["user_template"]
    base = f"https://huggingface.co/{repo}/resolve/{pin['revision']}"
    stem = repo.replace("/", "--")
    tokens = {}
    config = {}
    if digest := profile.get("tokenizer_config_sha256"):
        blob = load_source(
            sources / f"{stem}.config.json", f"{base}/tokenizer_config.json", fetch
        )
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Changed tokenizer configuration for {repo}")
        config = json.loads(blob)
        for name in ("bos_token", "eos_token"):
            value = config.get(name)
            tokens[name] = value["content"] if isinstance(value, dict) else value
    if profile.get("embedded_template"):
        # The digest for Nanbeige covers the decoded template field.
        data = config["chat_template"].encode()
        url = f"{base}/tokenizer_config.json"
    else:
        url = f"{base}/chat_template.jinja"
        data = load_source(sources / f"{stem}.jinja", url, fetch)
    if hashlib.sha256(data).hexdigest() != profile["sha256"]:
        raise ValueError(f"Changed template for {repo}")
    return _compile_jinja_template(data.decode()), url, tokens


def expected(template, tokenizer, text, tokens, repo):
    # The Devstral Small 2 PixtralProcessor reserves [IMG] in text-only requests.
    if repo == "mistralai/Devstral-Small-2-24B-Instruct-2512" and "[IMG]" in text:
        return None
    # The two Audio Flamingo processors reject audio placeholders without clips.
    if repo in ("nvidia/audio-flamingo-3-hf", "nvidia/audio-flamingo-next-hf") and "<sound>" in text:
        return None
    # Kanana O's processor checks the rendered placeholder count against
    # supplied media. No media is present in this scalar suite.
    if repo == "kakaocorp/kanana-2-o-1.3b" and any(
        f"<|{name}|>" in text
        for name in (
            "vision_start",
            "vision_end",
            "image_pad",
            "video_pad",
            "audio_start",
            "audio_pad",
            "audio_end",
        )
    ):
        return None
    try:
        full = render(template, text, **tokens)
    except TemplateError as exc:
        if repo == "microsoft/Aion-1.0-Instruct-2.3B" and str(exc).startswith(
            "aion chat template: content of a 'user' message contains reserved control token "
        ):
            return None
        if str(exc) not in (
            "No user query found in messages.",
            "Message content contains image special token <｜deepseek_image｜>. Images should be provided as image content blocks.",
        ):
            raise
        return None
    return len(tokenizer.encode(full, add_special_tokens=False).ids)


def check(counter, text, want, quality):
    try:
        value = counter.user_message(text)
    except ValueError as exc:
        if want is not None or not any(
            reason in str(exc)
            for reason in (
                "requires a user query",
                "requires an image content block",
                "reserves media markers",
                "reserves control tokens",
                "reserves <sound> for audio inputs",
            )
        ):
            raise
        return
    if want is None or value["tokens"] != want or value["quality"] != quality:
        raise ValueError(
            f"Incorrect single-user count on {text[:40]!r}: {want} vs {value}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "sources", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument(
        "--scalar-fixture",
        type=Path,
        help="also write all scalar chat reference vectors for the offline Rust tests",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        help="restrict to a pinned template (repeatable) and skip hosted diagnostics",
    )
    args = parser.parse_args()
    hosted = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    suites = {
        s: [r["text"] for r in json.loads((FIXTURES / (s + ".json")).read_bytes())]
        for s in ("common_prompts", "tokenizer_edges")
    }
    suites["korean"] = list(
        json.loads((FIXTURES / "korean_text.json").read_bytes())["examples"].values()
    )
    suites["scalar"] = SCALAR_EXAMPLES
    if args.checkpoint:
        suites["korean_tokenizers"] = json.loads(
            (ROOT / "docs/evidence/korean-tokenizers.json").read_bytes()
        )["cases"]
    if not args.checkpoint:
        suites["diagnostics"] = list(
            diagnostic_texts(args.sources, hosted, args.fetch).values()
        )
    whitespace = [chr(i) for i in range(0x110000) if chr(i).isspace()]
    suites["template_edges"] = (
        EXAMPLES
        + [ch + "x" + ch for ch in whitespace]
        + [
            " \t<tool_response></tool_response>\x1f",
            "<tool_response>",
            "</tool_response>",
            "\n" * 512,
            "A" + "\u0301" * 128,
            "\x00\x1c\x1f\x00",
            "𐐀" * 16384,
        ]
    )
    report = {
        "attribution": hosted["attribution"],
        "suite_sizes": {k: len(v) for k, v in suites.items()},
        "checkpoints": {},
        "models": {},
        "gateway": [],
    }
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    scalar = {}
    for repo, pin in pins.items():
        if args.checkpoint and repo not in args.checkpoint:
            continue
        profile = pin.get("user_template")
        if profile is None or profile["style"] in (
            "gemini4_vertex",
            "mistral_tekken",
            "kimi_k2",
            "kimi_k3",
            "qwen4",  # Ranked segments. The compatibility Jinja cannot reproduce the IDs.
        ):
            continue
        template, url, tokens = load_template(repo, pin, args.sources, args.fetch)
        tok = Tokenizer.from_file(str(args.cache / pin["sha256"]))
        tok.no_padding()
        tok.no_truncation()
        truth = {
            name: [expected(template, tok, text, tokens, repo) for text in texts]
            for name, texts in suites.items()
        }
        report["checkpoints"][repo] = {
            "template": url,
            "sha256": profile["sha256"],
            "tokenizer_sha256": pin["sha256"],
            "known_answers": dict(
                zip(EXAMPLES, truth["template_edges"][: len(EXAMPLES)], strict=True)
            ),
        }
        for index, model in enumerate(profile["models"]):
            quality = "exact" if model == repo else "estimate"
            if profile["style"] in SCALAR_STYLES:
                if model in scalar or None in truth["scalar"]:
                    raise ValueError(f"Invalid scalar reference for {model}")
                scalar[model] = truth["scalar"]
            with Counter(model, cache=args.cache) as counter:
                for name, texts in suites.items():
                    for text, want in zip(texts, truth[name], strict=True):
                        check(counter, text, want, quality)
                if index == 0:
                    # Every added-token literal is also tested inside a user message.
                    markers = tok.get_added_tokens_decoder().values()
                    for marker in markers:
                        check(
                            counter,
                            marker.content,
                            expected(template, tok, marker.content, tokens, repo),
                            quality,
                        )
                    report["checkpoints"][repo]["added_token_literals_checked"] = len(
                        markers
                    )
                if repo in (
                    "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
                    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
                ):
                    for directive in (
                        "한글 /no_think",
                        "/no_think /think",
                        "/no_think </think>",
                        "<_end_think>",
                        "/th/thinkink",
                    ):
                        want = expected(template, tok, directive, tokens, repo)
                        check(counter, directive, want, quality)
                if not args.checkpoint and model in GATEWAY:
                    for text, request_id, count, url in gateway_examples(
                        model, args.sources, args.fetch
                    ):
                        report["gateway"].append(
                            {
                                "model": model,
                                "source": url,
                                "response_id": request_id,
                                "text": text,
                                "reported": count,
                                "local": counter.user_message(text)["tokens"],
                                "local_raw": counter.text(text)["tokens"],
                            }
                        )
            report["models"][model] = {
                "checkpoint": repo,
                "quality": quality,
                "accepted": {
                    name: sum(n is not None for n in v) for name, v in truth.items()
                },
                "rejected": {name: v.count(None) for name, v in truth.items()},
            }
    if args.checkpoint:
        missing = set(args.checkpoint) - report["checkpoints"].keys()
        if missing:
            parser.error(f"no Jinja verification for {sorted(missing)}")
    if args.scalar_fixture:
        # Do not replace the fixture with a partial run. Use reference counts,
        # never the values returned by the implementation under test.
        required = {
            model
            for pin in pins.values()
            if (profile := pin.get("user_template", {})).get("style") in SCALAR_STYLES
            for model in profile["models"]
        }
        if scalar.keys() != required:
            parser.error(f"missing scalar templates for {sorted(required - scalar.keys())}")
        rows = {"texts": SCALAR_EXAMPLES, "counts": dict(sorted(scalar.items()))}
        args.scalar_fixture.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
