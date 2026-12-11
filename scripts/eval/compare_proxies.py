"""Compare every v1.1 generic model on a shared set of UTF-8 inputs. See docs/studies/proxy-coverage.md."""

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_tokenizer import install

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures"
sys.path.insert(0, str(ROOT / "bindings/python"))
from lexcount import Counter


def read(path):
    return json.loads(path.read_bytes())


def pattern_from_source(path):
    module = ast.parse(path.read_bytes())
    assignment = next(
        n
        for n in ast.walk(module)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "pat_str"
    )
    expr = assignment.value
    if isinstance(expr, ast.Constant):
        return expr.value
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "join"
    ):
        return ast.literal_eval(expr.func.value).join(ast.literal_eval(expr.args[0]))
    raise ValueError(f"Unrecognized provider pattern in {path}")


def reference_counts(repo, pin, cache, sources, texts, fetch):
    path = cache / pin["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError(f"Invalid cached artifact for {repo}")
    if pin.get("chunking") == "dashscope":
        from importlib.metadata import version

        from dashscope.legacy_1x.tokenizers.qwen_tokenizer import QwenTokenizer

        if version("dashscope") != "2.1.5":
            raise ValueError("The Qwen reference requires dashscope==2.1.5")
        ref = QwenTokenizer(str(path))
        return [len(ref.encode(t)) for t in texts]
    if pin.get("format") == "tekken":
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        ref = Tekkenizer.from_file(path)
        return [len(ref.encode(t, bos=False, eos=False)) for t in texts]
    if pin.get("format") == "tiktoken":
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        source = sources / pin["revision"] / pin["pattern_source"]
        if fetch and not source.exists():
            url = (
                f"https://huggingface.co/{repo}/resolve/{pin['revision']}/{source.name}"
            )
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != pin["pattern_sha256"]:
                raise ValueError(f"Provider source checksum mismatch for {repo}")
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(data)
        if hashlib.sha256(source.read_bytes()).hexdigest() != pin["pattern_sha256"]:
            raise ValueError(f"Invalid provider pattern source for {repo}")
        ref = tiktoken.Encoding(
            name=repo,
            pat_str=pattern_from_source(source),
            mergeable_ranks=load_tiktoken_bpe(str(path)),
            special_tokens={},
        )
        # The fixed common corpus fits inside Moonshot's first split boundary.
        if pin.get("chunking") == "kimi" and any(
            len(t) > 400_000 or re.search(r"\S{25001}|\s{25001}", t) for t in texts
        ):
            raise ValueError("Longer corpus requires the provider's run splitting")
        return [len(ref.encode_ordinary(t)) for t in texts]
    from tokenizers import Tokenizer

    ref = Tokenizer.from_file(str(path))
    ref.no_truncation()
    ref.no_padding()
    return [len(ref.encode(t, add_special_tokens=False).ids) for t in texts]


def errors(counts, truth):
    delta = [abs(a - b) for a, b in zip(counts, truth, strict=True)]
    return {
        "matches": delta.count(0),
        "max_abs": max(delta),
        "wape": sum(delta) / sum(truth),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="Pinned Python tokenizer sources by revision",
    )
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Explicitly provision missing public files before comparing",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--corpus",
        choices=("common_prompts", "tokenizer_edges"),
        default="common_prompts",
    )
    args = p.parse_args()
    corpus_path = FIXTURES / f"{args.corpus}.json"
    prompts = read(corpus_path)
    texts = [case["text"] for case in prompts]
    cohort = read(FIXTURES / "proxy_cohort.json")
    models = {m["id"]: m for m in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    with Counter("gpt-4o") as proxy:
        baseline = [proxy.text(t)["tokens"] for t in texts]
    result = {
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "prompts": [c["id"] for c in prompts],
        "baseline_tokens": baseline,
        "models": {},
    }
    by_repo = {}
    for model in cohort:
        repo = models[model].get("artifact")
        if args.fetch and repo and not (args.cache / pins[repo]["sha256"]).is_file():
            install(model, args.cache)
        with Counter(model, cache=args.cache) as c:
            counts = [c.text(t) for t in texts]
        actual = [x["tokens"] for x in counts]
        method = counts[0]["method"]
        oracle = None
        truth = None
        kind = None
        if repo:
            pin = pins[repo]
            if pin["sha256"] not in method:
                raise ValueError(f"{model} unexpectedly used {method}")
            # A comparison with the candidate used to implement an inferred model
            # cannot measure error against that model. Its independent scores
            # come from the held-out service recordings instead.
            if models[model]["backend"] == "inferred":
                repo = None
        if repo:
            pin = pins[repo]
            if repo not in by_repo:
                by_repo[repo] = reference_counts(
                    repo, pin, args.cache, args.sources, texts, args.fetch
                )
            truth = by_repo[repo]
            oracle = repo
            kind = (
                "provider_local"
                if repo.startswith("cohere-public/")
                or pin.get("chunking") == "dashscope"
                else "checkpoint"
            )
        elif model in prompts[0].get("provider_input_tokens", {}):
            truth = [c["provider_input_tokens"][model] - 6 for c in prompts]
            kind = "provider_recording"
            oracle = "recorded OpenAI Responses input_tokens minus six framing tokens"
        result["models"][model] = {
            "method": method,
            "tokens": actual,
            "evidence": kind,
            "reference": oracle,
            "reference_tokens": truth,
            "measured": errors(actual, truth) if truth is not None else None,
            "baseline": errors(baseline, truth) if truth is not None else None,
        }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    scored = [v for v in result["models"].values() if v["measured"]]
    print(f"{len(cohort)} IDs × {len(texts)} prompts; {len(scored)} scored IDs")


if __name__ == "__main__":
    main()
