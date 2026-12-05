"""Compare Grok word segmentation with public HTTP recordings and independent examples."""

import argparse
import base64
import hashlib
import json
import re
import shlex
from contextlib import ExitStack
from itertools import accumulate
from pathlib import Path

import regex
import tiktoken

from compare_proxies import ROOT, Counter, read
from score_hosted_probes import diagnostic_texts, load_source
from score_sdk_recordings import PREFIX, REV, git

MODELS = ("grok-4.20-0309-non-reasoning", "grok-4.20-0309-reasoning", "grok-4.3")
MULTI = "grok-4.20-multi-agent-0309"
PAGES = {
    MODELS[0]: "2a50a6be236ae3651f5efddf03d196be6faf376f0089c0aaddfdcf716b5d1541",
    MODELS[1]: "947538acd54b9f560762794120ae0d1237fe15825355f0bf4d3876b4f46e4290",
    MODELS[2]: "1c1e3b7f5a535524bfdf2facce85502a35630b2a578f34f590fff79bcbc9e42d",
    MULTI: "2ce46096f54e8449fb2ed5e2c81fbfe19fde9f6fbb3817812ac85cf9e7643db5",
}


class WordReference:
    """Independent implementation using the unfiltered upstream ranks in Python."""

    def __init__(self, cache):
        pin = read(ROOT / "data/artifacts.json")["xai-org/grok-2"]
        data = (cache / pin["sha256"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError("Changed Grok rank file")
        self.base = tiktoken.get_encoding("o200k_base")
        self.pattern = regex.compile(self.base._pat_str)
        self.words = tiktoken.Encoding(
            name="grok_word_reference",
            pat_str=self.base._pat_str,
            mergeable_ranks={
                bytes(e["bytes"]): e["token"]
                for e in json.loads(data)["regular_tokens"]
            },
            special_tokens={},
        )

    def pieces(self, text):
        for match in self.pattern.finditer(text):
            piece = match.group()
            word = piece.removeprefix(" ")
            encoder = self.words if word.isascii() and word.isalpha() else self.base
            for token in encoder.encode_ordinary(piece):
                yield encoder.decode_single_token_bytes(token)

    def boundaries(self, parts, runtime_count):
        text = "".join(parts)
        expected = list(self.pieces(text))
        if b"".join(expected) != text.encode() or len(expected) != runtime_count:
            raise ValueError("Independent reference differs from runtime")
        generic = self.base.decode_tokens_bytes(self.base.encode_ordinary(text))
        actual = [part.encode() for part in parts]

        # End of text is trivially shared by all three segmentations.
        def ends(pieces):
            return set(list(accumulate(map(len, pieces)))[:-1])

        edges = ends(actual)
        return {
            "fragment_boundaries": len(edges),
            "generic_shared": len(edges & ends(generic)),
            "word_profile_shared": len(edges & ends(expected)),
            "generic_identical": actual == generic,
            "word_profile_identical": actual == expected,
        }


def raw_score(text, observed, baseline, words):
    return {
        "observed": observed,
        "baseline": baseline.text(text)["tokens"],
        "word_profile": words.text(text)["tokens"],
    }


def summarize(rows):
    out = {"n": len(rows)}
    for key in ("baseline", "word_profile"):
        errors = [abs(r[key] - r["observed"]) for r in rows]
        out[key] = {
            "matches": errors.count(0),
            "absolute_error_sum": sum(errors),
            "max_error": max(errors, default=0),
        }
    return out


def request_text(request):
    if request.get("tools") or request.get("instructions"):
        return None
    messages = request.get("messages", request.get("input"))
    if isinstance(messages, str):
        return messages
    if (
        isinstance(messages, list)
        and len(messages) == 1
        and messages[0].get("role") == "user"
        and isinstance(messages[0].get("content"), str)
    ):
        return messages[0]["content"]
    return None


def local_recordings(args, model, baseline, words, reference):
    folder = PREFIX + "xai/" + model.replace("-", "_").replace(".", "_")
    paths = (
        git(args.repo, "ls-tree", "-r", "--name-only", REV, folder)
        .decode()
        .splitlines()
    )
    rows = []
    offset = None
    for path in paths:
        d = json.loads(git(args.repo, "show", f"{REV}:{path}"))
        if d["response"]["status"] != 200:
            continue
        request = json.loads(
            base64.b64decode(d["request"]["body"]["b64"], validate=True)
        )
        if request["model"] != model:
            raise ValueError(path)
        item = {"fixture": Path(path).stem}
        if d["streaming"]:
            payload = b"".join(
                base64.b64decode(c["b64"], validate=True) for c in d["chunks"]
            )
            events = [
                json.loads(line[6:])
                for line in payload.decode().splitlines()
                if line.startswith("data: {")
            ]
            chunks = [e for e in events if e.get("object") == "chat.completion.chunk"]
            if not chunks:
                continue
            if any(e["model"] != model for e in chunks):
                raise ValueError(path)
            choices = [ch for e in chunks for ch in e.get("choices", [])]
            parts = [
                c["delta"]["content"] for c in choices if c["delta"].get("content")
            ]
            if not parts or not any(
                c.get("finish_reason") in ("stop", "length") for c in choices
            ):
                continue
            text = "".join(parts)
            item["visible_sse_fragments"] = raw_score(text, len(parts), baseline, words)
            item["boundaries"] = reference.boundaries(
                parts, item["visible_sse_fragments"]["word_profile"]
            )
            usages = [e["usage"] for e in chunks if e.get("usage")]
            if usages:
                item["visible_completion"] = raw_score(
                    text, usages[-1]["completion_tokens"], baseline, words
                )
        else:
            b = d["response"]["body"]
            if not b or b.get("model") != model or not b.get("choices"):
                continue
            u = b["usage"]
            if item["fixture"] == "basic":
                if request_text(request) != "Hello world!":
                    raise ValueError("Changed frame control")
                if (
                    baseline.text("Hello world!")["tokens"]
                    != words.text("Hello world!")["tokens"]
                ):
                    raise ValueError("Control counts differ")
                offset = u["prompt_tokens"] - words.text("Hello world!")["tokens"]
            ch = b["choices"][0]
            text = ch["message"].get("content")
            if not text or ch["finish_reason"] not in ("stop", "length"):
                continue
            # On these direct Chat Completions receipts, reasoning is accounted separately.
            if (
                u["total_tokens"]
                != u["prompt_tokens"]
                + u["completion_tokens"]
                + u["completion_tokens_details"]["reasoning_tokens"]
            ):
                raise ValueError("Unexpected direct xAI accounting")
            item["finish_reason"] = ch["finish_reason"]
            item["visible_completion"] = raw_score(
                text, u["completion_tokens"], baseline, words
            )
        rows.append(item)
    if offset is None:
        raise ValueError("Missing control")
    return rows, offset


def cloudflare(args, model, baseline, words, offset):
    url = f"https://developers.cloudflare.com/ai/models/xai/{model}/index.md"
    data = load_source(args.sources / f"cf-{model}.md", url, args.fetch)
    if hashlib.sha256(data).hexdigest() != PAGES[model]:
        raise ValueError(f"Changed Cloudflare examples for {model}")
    sections = re.split(r"^\s*--data '", data.decode(), flags=re.MULTILINE)[1:]
    rows = []
    for section in sections:
        (argument,) = shlex.split("'" + section.split("\n```", 1)[0])
        request = json.loads(argument)
        if request.get("model") != "xai/" + model:
            raise ValueError("Unexpected request model")
        match = re.search(r"^```json\s*\n(.*?)^```", section, re.MULTILINE | re.DOTALL)
        response = json.loads(match[1])
        streamed = isinstance(response, list)
        if streamed:
            response = next(
                e for e in reversed(response) if isinstance(e, dict) and e.get("usage")
            )
        if response["model"] != model:
            raise ValueError("Unexpected response model")
        item = {"response_id": response["id"]}
        u = response["usage"]
        t = request_text(request)
        if t is not None and offset is not None:
            # Inspect the predicted request total using the independent ReqLLM control.
            item["request_input"] = raw_score(t, u["prompt_tokens"], baseline, words)
            for key in ("baseline", "word_profile"):
                item["request_input"][key] += offset
        if not streamed:
            if "choices" in response:
                choice = response["choices"][0]
                if choice["finish_reason"] not in ("stop", "length"):
                    continue
                reply = choice["message"]["content"]
                target = u["completion_tokens"]
                if (
                    u["total_tokens"]
                    != u["prompt_tokens"]
                    + target
                    + u["completion_tokens_details"]["reasoning_tokens"]
                ):
                    raise ValueError("Unexpected xAI chat usage")
            else:
                output = response["output"]
                if response["status"] != "completed" or any(
                    v["type"] != "message" for v in output
                ):
                    continue
                reply = "".join(
                    p["text"]
                    for msg in output
                    for p in msg["content"]
                    if p["type"] == "output_text"
                )
                target = (
                    u["output_tokens"] - u["output_tokens_details"]["reasoning_tokens"]
                )
            item["visible_completion"] = raw_score(reply, target, baseline, words)
        rows.append(item)
    return {
        "source": url,
        "records": rows,
        "visible_completion_summary": summarize(
            [r["visible_completion"] for r in rows if "visible_completion" in r]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sources", "repo", "cache", "diagnostics", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    report = {
        "reqllm_source": f"https://github.com/agentjido/req_llm/tree/{REV}/{PREFIX}xai",
        "models": {},
    }
    reference = WordReference(args.cache)
    fixtures = ROOT / "tests/fixtures"
    samples = [
        row["text"]
        for file in ("common_prompts.json", "tokenizer_edges.json")
        for row in read(fixtures / file)
    ]
    samples.extend(
        diagnostic_texts(
            args.diagnostics, read(fixtures / "hosted_probe_sources.json"), args.fetch
        ).values()
    )
    expected = [sum(1 for _ in reference.pieces(s)) for s in samples]
    report["independent_implementation_inputs"] = len(expected)
    with ExitStack() as stack:
        baseline = stack.enter_context(Counter("gpt-4o"))
        for model in (*MODELS, MULTI):
            # Test the proposed profile on multi-agent separately from its runtime fallback.
            words = stack.enter_context(
                Counter(model if model != MULTI else "grok-4.3", cache=args.cache)
            )
            if (
                read(ROOT / "data/artifacts.json")["xai-org/grok-2"]["sha256"]
                not in words.text("")["method"]
            ):
                raise ValueError("Missing Grok rank file")
            row = {}
            offset = None
            if model != MULTI:
                if [words.text(s)["tokens"] for s in samples] != expected:
                    raise ValueError("Rust and Python disagree on shared inputs")
                direct, offset = local_recordings(
                    args, model, baseline, words, reference
                )
                row["reqllm_records"] = direct
                row["single_user_request_offset"] = offset
            row["cloudflare"] = cloudflare(args, model, baseline, words, offset)
            report["models"][model] = row
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
