"""Refresh tests/fixtures/contracts/image-processors.json with upstream processors.

Run offline after provisioning tokenizer assets. No model weights or remote code.
Use transformers 5.23.0, tokenizers 0.23.3, torch 2.8.0 and torchvision 0.23.0.
The prompt count includes the replacement for one image, without a chat template.
Use processor class defaults. Gemma configs agree with these sizing defaults.
The Llama result describes the Transformers implementation, not Bedrock.
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import (
    EmbeddingGemma2Processor,
    EmbeddingGemma2VideoProcessor,
    Gemma4AudioFeatureExtractor,
    Gemma4ImageProcessor,
    Gemma4Processor,
    Gemma4UnifiedAudioFeatureExtractor,
    Gemma4UnifiedImageProcessor,
    Gemma4UnifiedProcessor,
    Gemma4UnifiedVideoProcessor,
    Gemma4VideoProcessor,
    Llama4ImageProcessor,
    Llama4Processor,
    PreTrainedTokenizerFast,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/contracts/image-processors.json"

# Square, non-square, boundaries on both sides of a merged cell, extreme
# aspect ratios, exact budget divisors and images larger than the canvas.
GEMMA = [
    (1, 1),
    (47, 48),
    (48, 49),
    (336, 336),
    (480, 480),
    (480, 479),
    (640, 480),
    (480, 640),
    (768, 768),
    (960, 672),
    (961, 672),
    (959, 672),
    (1280, 720),
    (1080, 1920),
    (1920, 1080),
    (2048, 2048),
    (1, 281),
    (1121, 1),
]
LLAMA = [
    (1, 1),
    (335, 335),
    (336, 336),
    (336, 337),
    (337, 336),
    (337, 337),
    (480, 480),
    (672, 672),
    (673, 672),
    (336, 1009),
    (1280, 720),
    (1344, 1344),
    (1345, 1344),
    (1080, 1920),
    (1920, 1080),
    (2048, 2048),
    (5376, 336),
    (5377, 336),
    (20, 6144),
    (8192, 1),
]
# Gemma 4 and EmbeddingGemma 2 default to 280 soft image tokens.
# Explicit overrides are Tocolo's low/high/original conventions.
BUDGETS = {"auto": None, "low": 70, "high": 560, "original": 1120}


def processor(model, engine):
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=engine)
    if model.startswith("meta-llama/"):
        return Llama4Processor(
            image_processor=Llama4ImageProcessor(), tokenizer=tokenizer
        )
    tokenizer.boi_token = "<|image>"
    tokenizer.eoi_token = "<image|>"
    tokenizer.image_token = "<|image|>"
    tokenizer.image_token_id = tokenizer.convert_tokens_to_ids(tokenizer.image_token)
    if model == "google/embeddinggemma-2":
        return EmbeddingGemma2Processor(
            Gemma4AudioFeatureExtractor(),
            Gemma4ImageProcessor(),
            tokenizer,
            EmbeddingGemma2VideoProcessor(),
        )
    if model == "google/gemma-4-12B-it":
        return Gemma4UnifiedProcessor(
            Gemma4UnifiedAudioFeatureExtractor(),
            Gemma4UnifiedImageProcessor(),
            tokenizer,
            Gemma4UnifiedVideoProcessor(),
        )
    return Gemma4Processor(
        Gemma4AudioFeatureExtractor(),
        Gemma4ImageProcessor(),
        tokenizer,
        Gemma4VideoProcessor(),
    )


def capture(assets, model, digest, sizes, details):
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"invalid tokenizer digest for {model}")
    raw = (assets / digest).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"wrong tokenizer for {model}")
    engine = Tokenizer.from_buffer(raw)
    engine.no_padding()
    engine.no_truncation()
    proc = processor(model, engine)
    rows = []
    for w, h in sizes:
        image = torch.zeros((3, h, w), dtype=torch.uint8)
        row = [w, h]
        for detail in details:
            budget = BUDGETS[detail]
            kwargs = {} if budget is None else {"max_soft_tokens": budget}
            features = proc.image_processor(
                image, return_tensors="pt", input_data_format="channels_first", **kwargs
            )
            prompt = proc.replace_image_token(features, 0)
            row.append(len(engine.encode(prompt, add_special_tokens=False).ids))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--write", action="store_true", help="replace the checked-in fixture"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    result = {
        p: version(p).split("+", 1)[0]
        for p in ("transformers", "tokenizers", "torch", "torchvision")
    }
    for key, family, sizes, details in [
        ("gemma4", "google/gemma-4-", GEMMA, list(BUDGETS)),
        ("llama4", "meta-llama/Llama-4-", LLAMA, ["auto"]),
    ]:
        models = {
            m: {k: pins[m][k] for k in ("revision", "sha256")}
            for m in sorted(pins)
            if m.startswith(family)
            or (key == "gemma4" and m == "google/embeddinggemma-2")
        }
        rows = None
        for model, pin in models.items():
            captured = capture(args.assets, model, pin["sha256"], sizes, details)
            if rows is not None and rows != captured:
                raise ValueError(
                    f"processor counts differ for {model}, split the fixture"
                )
            rows = captured
        if not rows:
            raise ValueError(f"no cases for {family}")
        result[key] = {"models": models, "details": details, "rows": rows}
        print(key, len(rows) * len(models) * len(details), "image replacements")
    if args.write:
        FIXTURE.write_text(json.dumps(result, indent=2) + "\n")
    elif result != json.loads(FIXTURE.read_bytes()):
        raise ValueError("processor results changed, review before using --write")


if __name__ == "__main__":
    main()
