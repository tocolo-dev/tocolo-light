"""Replay published Gemini 4 examples. Reads public documents and archived Git objects."""

import argparse
import hashlib
import json
import re
import shlex
import subprocess
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from score_public_usage import Counter
from score_responses import blob

EXPERIMENT = "060073b44bddcb822d5555d517b7280806a64df6"
PINS = {
    "gemini-4-argon": "0f1a71186ae6b2c0b8a2b6fa8ac0b9b9414ffd3733fc55e5046b83d723c7a68a",
    "gemini-4-carbon": "affeb55e2e6ec9d0b2af6ac2c37e25e3bd88bce6a3f49b26382d00bcc19e45ec",
    "gemini-4-hydrogen": "eb21ee9f6d4d403bed2ff6c07c7d133c0665ffff1d18c9b1d62ee7fbccaf14cf",
    "gemini-4-neon": "f755443b472b2f13d15776868049f52f5d2b5c0ded0037bbfcafb45659593324",
}
CANDIDATES = {
    "generic": "gpt-4o",
    "gemma2": "gemini-embedding-2",
    "gemma3": "gemini-2.5-pro",
    "gemini4_reconstructed": "gemini-4-argon",
}


def digest(data):
    encoded = json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def examples(model, directory, fetch):
    url = f"https://developers.cloudflare.com/ai/models/google/{model}/index.md"
    path = directory / (model.removeprefix("gemini-4-") + ".md")
    if fetch and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "30", url, "-o", path],
            check=True,
        )
    blocks = re.split(
        r"^```bash\n", path.read_text().split("## Parameters")[0], flags=re.MULTILINE
    )
    rows = []
    for block in blocks[1:]:
        command, response_blocks = block.split("\n```\n", 1)
        # Read the JSON payload from the published command without invoking a shell.
        args = shlex.split(command)
        body = json.loads(args[args.index("--data") + 1])
        for raw in re.findall(
            r"^```json\n(.*?)^```$", response_blocks, flags=re.MULTILINE | re.DOTALL
        ):
            if "... response truncated ..." in raw:
                continue
            result = json.loads(raw)
            if (
                result.get("modelVersion") != model
                or body["model"] != f"google/{model}"
            ):
                raise ValueError(f"Unexpected model on {url}")
            inp = body["input"]
            items = (
                [inp["systemInstruction"]] if "systemInstruction" in inp else []
            ) + inp["contents"]
            parts = [part for item in items for part in item["parts"]]
            usage = result["usageMetadata"]
            output = result["candidates"][0]["content"]["parts"]
            if not all(set(p) == {"text"} for p in parts) or not all(
                "text" in p and not p.get("thought") for p in output
            ):
                raise ValueError(f"Expected text-only example on {url}")
            if usage["promptTokensDetails"] != [
                {"modality": "TEXT", "tokenCount": usage["promptTokenCount"]}
            ]:
                raise ValueError("Mixed or inconsistent prompt usage")
            rows.append(
                {
                    "request": inp,
                    "response_id": result["responseId"],
                    "date": result["createTime"],
                    "input_tokens": usage["promptTokenCount"],
                    "output_tokens": usage["candidatesTokenCount"],
                    "visible_text": "".join(p["text"] for p in output),
                }
            )
    if not rows or digest(rows) != PINS[model]:
        raise ValueError(f"Published examples changed for {model}")
    return rows


def output_scores(samples, counters):
    clean = {
        text: next(iter(counts)) for text, counts in samples.items() if len(counts) == 1
    }
    summary = {}
    for k, counter in counters.items():
        errors = [abs(counter.text(t)["tokens"] - n) for t, n in clean.items()]
        summary[k] = {
            "exact": errors.count(0),
            "max_error": max(errors),
            "sum_absolute_error": sum(errors),
            "wape": sum(errors) / sum(clean.values()),
        }
    return {
        "distinct_scored": len(clean),
        "conflicting_texts_excluded": len(samples) - len(clean),
        "scores": summary,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("sources", "experiment", "cache", "output"):
        p.add_argument(f"--{arg}", required=True, type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    report = {
        "experiment_revision": EXPERIMENT,
        "cloudflare_inputs": {},
        "visible_outputs": {},
    }
    outputs = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
    with ExitStack() as stack:
        counters = {
            k: stack.enter_context(Counter(m, cache=args.cache))
            for k, m in CANDIDATES.items()
        }
        if any("missing_asset" in c.text("")["method"] for c in counters.values()):
            raise ValueError("Provision the Gemma and reconstructed Gemini tokenizers")
        for model in sorted(PINS):
            records = examples(model, args.sources, args.fetch)
            report["cloudflare_inputs"][model] = []
            for r in records:
                inp = r["request"]
                items = (
                    [inp["systemInstruction"]] if "systemInstruction" in inp else []
                ) + inp["contents"]
                texts = [part["text"] for item in items for part in item["parts"]]
                report["cloudflare_inputs"][model].append(
                    {
                        "request_sha256": digest(inp),
                        "date": r["date"],
                        "response_id": r["response_id"],
                        "roles": (["system"] if "systemInstruction" in inp else [])
                        + [item["role"] for item in inp["contents"]],
                        "request_tokens": r["input_tokens"],
                        "sum_raw": {
                            k: sum(c.text(t)["tokens"] for t in texts)
                            for k, c in counters.items()
                        },
                    }
                )
                if (
                    model != "gemini-4-neon"
                    and len(items) == 1
                    and items[0].get("role") == "user"
                    and len(texts) == 1
                ):
                    with Counter(model, cache=args.cache) as route:
                        report["cloudflare_inputs"][model][-1][
                            "single_user_estimate"
                        ] = route.user_message(texts[0])["tokens"]
                outputs[model]["cloudflare"][r["visible_text"]].add(r["output_tokens"])
        paths = subprocess.check_output(
            [
                "git",
                "-C",
                args.experiment,
                "ls-tree",
                "-r",
                "--name-only",
                EXPERIMENT,
                "results",
            ],
            text=True,
        )
        for path in paths.splitlines():
            if not re.fullmatch(
                r"results/(code|extract|sudoku)/(hydrogen|argon)-[1-5]\.json",
                path,
            ):
                continue
            r = json.loads(blob(args.experiment, EXPERIMENT, path))
            usage = r["usage"]
            n = usage["total_output_tokens"]
            if (
                usage["output_tokens_by_modality"]
                != [{"modality": "text", "tokens": n}]
                or not r["text"]
            ):
                raise ValueError(f"Inconsistent output usage in {path}")
            outputs[r["model"]]["experiment"][r["text"]].add(n)
        for model, suites in sorted(outputs.items()):
            report["visible_outputs"][model] = {
                name: output_scores(rows, counters) for name, rows in suites.items()
            }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
