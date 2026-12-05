"""Replay public Magistral and Sonar receipts and Grok 4.3 tokenizer comparisons."""

import argparse
import ast
import hashlib
import io
import json
import re
import tempfile
import tokenize
from pathlib import Path

import sentencepiece
from compare_proxies import ROOT, Counter, read
from mistral_common.protocol.instruct.chunk import TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from score_hosted_probes import (
    FIXTURES,
    diagnostic_texts,
    load_source,
    measured_counts,
    score,
)
from tokenizers import Tokenizer

PINS = {
    16272: "40ce40f42a85d1339a8d2d7716aa7b195298052b105c4ab1c55aeab4cb02001a",
    16911: "b993a883a619942a9b7aad9c10735913f1150931bf086759abff5a334d412349",
    148: "3f332d5ba0ea519d2fce2fab962fd1595f11bce33c7ed2566a1ab860e860631b",
    312: "ef51bf8a15e809499259b1dd10c2fa721acb860f98c1f1a17d68a329a8c137ec",
    220: "f9f56033db2e971e9c4f77f3fe9f967f00decc5d004ab8f4a54fa411568a6b39",
    276: "d1e914b88425977923670fc49ff6d1908a33ebce90309286bc47360201eef6bd",
}


def checked(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected input digest. Expected {digest}")
    return data


def issue(args, number):
    repo = (
        "BerriAI/litellm" if number in (16272, 16911) else "perplexityai/api-discussion"
    )
    url = f"https://api.github.com/repos/{repo}/issues/{number}"
    data = json.loads(
        load_source(args.sources / f"issue-{number}.json", url, args.fetch)
    )
    checked(data["body"].encode(), PINS[number])
    return data["body"], data["html_url"]


def magistral(args):
    pin = read(ROOT / "data/artifacts.json")["mistralai/Magistral-Small-2509"]
    data = checked((args.cache / pin["sha256"]).read_bytes(), pin["sha256"])
    # mistral-common selects the file format from the filename.
    with tempfile.TemporaryDirectory() as directory:
        file = Path(directory) / "tekken.json"
        file.write_bytes(data)
        sdk = MistralTokenizer.from_file(str(file))
    tokenizer = sdk.instruct_tokenizer
    results = []
    with Counter("magistral-medium-latest", cache=args.cache) as local:
        for number, run_id in [
            (16272, "c3c77283055240cbbaf6f01d384cfccb"),
            (16911, "9794d6bc96874f70ae253bafc82867e1"),
        ]:
            body, source = issue(args, number)
            (prompt,) = set(
                re.findall(r'"role":\s*"user",\s*"content":\s*"([^"]+)"', body)
            )
            chunks = [
                json.loads(line.strip()[6:])
                for line in body.splitlines()
                if line.strip().startswith("data: {")
            ]
            chunks = [row for row in chunks if row["id"] == run_id]
            if not all(row["model"] == "magistral-medium-2509" for row in chunks):
                raise ValueError("Unexpected Magistral response model")
            usage = chunks[-1]["usage"]
            request = ChatCompletionRequest(messages=[UserMessage(content=prompt)])
            row = {
                "source": source,
                "input_raw": local.text(prompt)["tokens"],
                "input_sdk_framed": len(sdk.encode_chat_completion(request).tokens),
                "input_reported": usage["prompt_tokens"],
            }
            # Only the first archive provides an uninterrupted reply.
            if number == 16272:
                thinking, answer = [], []
                for event in chunks:
                    content = event["choices"][0]["delta"]["content"]
                    if isinstance(content, str):
                        answer.append(content)
                    else:
                        for part in content:
                            thinking.extend(x["text"] for x in part["thinking"])
                thoughts, visible = "".join(thinking), "".join(answer)
                message = AssistantMessage(
                    content=[ThinkChunk(thinking=thoughts), TextChunk(text=visible)]
                )
                row.update(
                    output_raw_parts=sum(
                        local.text(t)["tokens"] for t in (thoughts, visible)
                    ),
                    output_sdk_framed=len(
                        tokenizer.encode_assistant_message(
                            message, is_before_last_user_message=False
                        )
                    ),
                    output_reported=usage["completion_tokens"],
                )
            results.append(row)
    return results


def sonar(args):
    rows = []
    with (
        Counter("deepseek-ai/DeepSeek-R1", cache=args.cache) as r1,
        Counter("gpt-4o") as generic,
    ):
        if (
            read(ROOT / "data/artifacts.json")["deepseek-ai/DeepSeek-R1"]["sha256"]
            not in r1.text("")["method"]
        ):
            raise ValueError("Missing R1 candidate")
        for number in (148, 312, 220, 276):
            body, source = issue(args, number)
            model = (
                "sonar-reasoning-pro" if number in (148, 312) else "sonar-deep-research"
            )
            if number == 312:
                payload, response = [
                    json.loads(b)
                    for b in re.findall(r"```[^\n]*\n(.*?)```", body, re.DOTALL)
                ]
                if payload["model"] != model or response["model"] != model:
                    raise ValueError("Unexpected reported model")
                messages = payload["messages"]
                usage = response["usage"]
                reply = response["choices"][0]["message"]["content"]
            elif number == 148:
                # Parse the archived SDK repr as data without executing the example.
                code = re.search(r"```python\n(.*?)```", body, re.DOTALL)[1]
                call = next(
                    n
                    for n in ast.walk(ast.parse(code))
                    if isinstance(n, ast.Call)
                    and any(k.arg == "messages" for k in n.keywords)
                )
                kwargs = {k.arg: k.value for k in call.keywords}
                if (
                    ast.literal_eval(kwargs["model"]) != model
                    or f"model='{model}'" not in body
                ):
                    raise ValueError("Unexpected SDK model")
                messages = ast.literal_eval(kwargs["messages"])
                tokens = re.search(
                    r"CompletionUsage\(completion_tokens=(\d+), prompt_tokens=(\d+)",
                    body,
                )
                usage = {
                    "completion_tokens": int(tokens[1]),
                    "prompt_tokens": int(tokens[2]),
                }
                suffix = body.split("ChatCompletionMessage(content=", 1)[1]
                reply = ast.literal_eval(
                    next(tokenize.generate_tokens(io.StringIO(suffix).readline)).string
                )
            else:
                code = next(
                    z
                    for z in re.findall(r"```[^\n]*\n(.*?)```", body, re.DOTALL)
                    if "api.perplexity.ai" in z
                )
                value = next(
                    n.value
                    for n in ast.walk(ast.parse(code))
                    if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "payload" for t in n.targets)
                )
                fields = dict(
                    zip([k.value for k in value.keys], value.values, strict=True)
                )
                if ast.literal_eval(fields["model"]) != model:
                    raise ValueError("Unexpected request model")
                messages = ast.literal_eval(fields["messages"])
                usage = {
                    "prompt_tokens": int(
                        re.search(r"""["']prompt_tokens["']\s*:\s*(\d+)""", body)[1]
                    )
                }
                reply = None
            texts = [m["content"] for m in messages]
            result = {
                "source": source,
                "model": model,
                "reported_request": usage["prompt_tokens"],
            }
            for label, counter in [("r1", r1), ("generic", generic)]:
                result[label + "_raw_input"] = sum(
                    counter.text(t)["tokens"] for t in texts
                )
                if reply is not None:
                    result[label + "_raw_output"] = counter.text(reply)["tokens"]
                    result["reported_output"] = usage["completion_tokens"]
            rows.append(result)
    return rows


def grok(args):
    manifest = read(FIXTURES / "hosted_probe_sources.json")
    model = "grok-4.3"
    samples = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    with Counter("gpt-4o") as generic:
        baseline = [generic.text(t)["tokens"] for t in samples.values()]
    observed = measured_counts(
        model,
        manifest["routes"][model],
        args.diagnostics,
        samples,
        baseline,
        args.fetch,
    )
    url1 = "https://raw.githubusercontent.com/xai-org/grok-1/7050ed204b8206bb8645c7b7bbef7252f79561b0/tokenizer.model"
    url2 = "https://huggingface.co/alvarobartt/grok-2-tokenizer/resolve/3616abf9e105e26f992891af8853ba36238bd450/tokenizer.json"
    sp = sentencepiece.SentencePieceProcessor(
        model_proto=checked(
            load_source(args.sources / "grok1.model", url1, args.fetch),
            "5c69d7cbad192fa2c9d14e2a77fbfdc11597c68907b043ddb0260e3d28eddd7f",
        )
    )
    hf = Tokenizer.from_buffer(
        checked(
            load_source(args.sources / "grok2-hf.json", url2, args.fetch),
            "63e538a53de71acf0585603a7f1f62cc66c5e6fa5763d753d10ad071f5c5d4fe",
        )
    )
    return {
        "sources": [url1, url2, manifest["methodology"]],
        "generic": score(samples, baseline, observed),
        "grok1": score(
            samples, [len(sp.encode(t)) for t in samples.values()], observed
        ),
        "grok2_conversion": score(
            samples,
            [len(hf.encode(t, add_special_tokens=False).ids) for t in samples.values()],
            observed,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("sources", "diagnostics", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            {
                "magistral_medium": magistral(args),
                "sonar": sonar(args),
                "grok_4_3": grok(args),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
