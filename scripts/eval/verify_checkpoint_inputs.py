"""Recompute checkpoint prompt fixtures offline, without Tocolo or model weights."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import tokenizers
import transformers
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads((ROOT / path).read_bytes())


def verify(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def stage(path, digest, destination):
    data = path.read_bytes()
    verify(hashlib.sha256(data).hexdigest(), digest, path)
    destination.write_bytes(data)


def stage_tokenizer(cache, model, directory):
    pin = read("data/artifacts.json")[model]
    digest = pin["sha256"]
    stage(cache / digest, digest, directory / "tokenizer.json")
    return pin


def embedding(cache, refs, directory, model, fixture, *, generation_prompt=False):
    directory = directory / model
    directory.mkdir(parents=True)
    stage_tokenizer(cache, model, directory)
    for ref in read("verification/references.json"):
        if f"/{model}/" in ref["url"]:
            name = ref["url"].split("/")[-1]
            stage(refs / ref["file"], ref["sha256"], directory / name)
    tokenizer = tokenizers.Tokenizer.from_file(str(directory / "tokenizer.json"))
    processor = transformers.AutoProcessor.from_pretrained(
        directory, use_fast=False, local_files_only=True, trust_remote_code=False
    )
    rows = read(f"tests/fixtures/{fixture}")
    for width, height, text, raw, total in rows:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        label = f"{model} {width}x{height} {text!r}"
        verify(len(encoded), raw, label)
        parts = [{"type": "image"}] if width else []
        if text:
            parts.append({"type": "text", "text": text})
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": parts}],
            tokenize=False,
            add_generation_prompt=generation_prompt,
        )
        images = [Image.new("RGB", (width, height))] if width else None
        result = processor(text=[prompt], images=images, return_tensors="np")
        verify(int(result["attention_mask"].sum()), total, label)
    print(f"{model}: {len(rows)} raw and processed pairs")


def korean(cache, sources, directory, evidence):
    corpus = read("docs/evidence/korean-tokenizers.json")
    verify(corpus["cases_sha256"], evidence["cases_sha256"], "Korean corpus")
    texts = corpus["cases"]
    for model in [*evidence["single_user"], "nlpai-lab/KURE-v3"]:
        checkpoint = directory / model
        checkpoint.mkdir(parents=True)
        pin = stage_tokenizer(cache, model, checkpoint)
        for name, digest in evidence["source_sha256"].items():
            if name.startswith(model + "/"):
                stage(sources / name, digest, checkpoint / Path(name).name)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False
        )
        if model in evidence["single_user"]:
            template = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
            verify(template, pin["user_template"]["sha256"], model)
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for text in texts
            ]
            rows = tokenizer(prompts, add_special_tokens=False)["input_ids"]
            verify(list(map(len, rows)), evidence["single_user"][model], model)
            print(f"{model}: {len(rows)} user prompts")
        else:
            config = json.loads(
                (checkpoint / "config_sentence_transformers.json").read_bytes()
            )
            prefixes = config["prompts"].values()
            verify(set(prefixes), set(evidence[model]), model)
            for prefix in prefixes:
                rows = tokenizer([prefix + text for text in texts])["input_ids"]
                verify(list(map(len, rows)), evidence[model][prefix], model)
                print(f"{model}: {len(rows)} prompts with {prefix!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument(
        "--refs", type=Path, default=ROOT / "target/verification/references"
    )
    parser.add_argument(
        "--korean-sources",
        type=Path,
        help="Also verify Korean templates under <org>/<model>/",
    )
    args = parser.parse_args()
    evidence = read("docs/evidence/korean-prompts.json")
    verify(tokenizers.__version__, evidence["tokenizers"], "tokenizers")
    verify(transformers.__version__, evidence["transformers"], "transformers")
    with TemporaryDirectory() as temp:
        embedding(
            args.cache, args.refs, Path(temp), "UCSC-VLAA/OpenEmbed-0.8B", "open_embed.json"
        )
        embedding(
            args.cache,
            args.refs,
            Path(temp),
            "Qwen/Qwen3-VL-Embedding-2B",
            "qwen_vl_embedding.json",
            generation_prompt=True,
        )
        if args.korean_sources:
            korean(args.cache, args.korean_sources, Path(temp), evidence)


if __name__ == "__main__":
    main()
