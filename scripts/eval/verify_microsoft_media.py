"""Compare Tocolo with Microsoft checkpoint processors on CPU.

Use Transformers 5.23.0, tokenizers 0.23.3, torch 2.8.0 and torchvision 0.23.0.
Set TOCOLO_LIBRARY to a local ffi build. Use --fetch once for static JSON
files at the revisions in data/artifacts.json. Omit it for offline replays.
No model weights, inference or checkpoint Python are used.
"""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path

import torch
from score_public_usage import ROOT, Counter
from transformers import (
    CLIPImageProcessor,
    Phi4MultimodalFeatureExtractor,
    Phi4MultimodalImageProcessor,
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from verify_sov_phonon import checkpoint

# SHA256 of preprocessor_config.json. Fara1.5 also has a nested image
# processor in processor_config.json that takes priority in Transformers 5.
FARA15 = "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"
NESTED = "4137155d473a4cb669681e332ce394ab4ac9515b3286d05d1a2f6323e2e4bc71"
FLORENCE = "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29"
CONFIGS = {
    "Phi-3-vision-128k-instruct": "7ac4fc569fc58a051e9d8ecca34bed7b23c9655d52062e1a1cfd1bf128fb1bad",
    "Phi-3.5-vision-instruct": "0f3d920fcec587bb425312d30b0660e1fabaf46a75961f2b75ddbb1ff92de01c",
    "Phi-4-multimodal-instruct": "9db19b9663fb86f04c0f11d3a9b7f65a19f13d4543fb4a15bd33f82b0c92d64f",
    "Fara-7B": "549c158011407dfb750d9ec578047cf76f5bfe365cd0aa069a50137d3f98d9dd",
    **{f"Fara1.5-{n}B": FARA15 for n in (4, 9, 27)},
    **{f"Florence-2-{s}": FLORENCE for s in ("base", "base-ft", "large", "large-ft")},
}
SIZES = [
    (64, 64),
    (448, 448),
    (448, 28),
    (448, 29),
    (449, 448),
    (448, 449),
    (896, 448),
    (448, 896),
    (1920, 1080),
    (1080, 1920),
    (3240, 2180),
]
SAMPLES = [400, 559, 560, 1519, 1520, 1679, 1680, 2959, 2960, 8000, 16000, 640000]


def phi3(width, height, budget):
    # Independently reconstruct the projected features from Microsoft's
    # image_processing_phi3_v.py (3) and processing_phi3_v.py (3.5).
    ratio = max(width, height) / min(width, height)
    valid = [x for x in range(1, budget + 1) if x * math.ceil(x / ratio) <= budget]
    long = 336 * max(valid)
    short = math.ceil(int(long / ratio) / 336) * 336
    w, h = (long, short) if width >= height else (short, long)
    # CLIP 14px grid, 2×2 projection, one separator per projected row.
    local = torch.empty(h // 14, w // 14)[::2, ::2]
    overview = torch.empty(24, 24)[::2, ::2]
    return 1 + sum(grid.numel() + len(grid) for grid in (local, overview))


def check(label, count, expected, unit):
    observed = count["tokens"], count["unit"], count["quality"]
    if observed != (expected, unit, "formula"):
        raise ValueError(f"{label} expected {expected} {unit}, got {observed}")


def verify(name, folder, counter):
    cfg = json.loads((folder / "preprocessor_config.json").read_bytes())
    unit = "tokens"
    if name.startswith("Phi-4"):
        ip = Phi4MultimodalImageProcessor(dynamic_hd=cfg["dynamic_hd"])
        audio = Phi4MultimodalFeatureExtractor(
            **{k: v for k, v in cfg.items() if k.startswith("audio_")}
        )
        for samples in SAMPLES:
            features = audio(
                torch.zeros(samples), sampling_rate=16000, return_tensors="pt"
            )
            check(
                (name, samples),
                counter.audio(samples, 16000, "input"),
                int(features.audio_embed_sizes[0]),
                "placeholders",
            )
    elif name.startswith("Fara"):
        tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
        if name.startswith("Fara1.5"):
            cfg = json.loads((folder / "processor_config.json").read_bytes())[
                "image_processor"
            ]
            proc = Qwen3VLProcessor(
                Qwen2VLImageProcessor(**cfg), tok, Qwen3VLVideoProcessor()
            )
        else:
            proc = Qwen2_5_VLProcessor(
                Qwen2VLImageProcessor(**cfg), tok, Qwen2VLVideoProcessor()
            )
    elif name.startswith("Florence"):
        ip = CLIPImageProcessor(**cfg)
        unit = "encoder_positions"

    for w, h in SIZES:
        image = torch.zeros((3, h, w), dtype=torch.uint8)
        if name.startswith("Fara"):
            result = proc(
                text="<|vision_start|><|image_pad|><|vision_end|>",
                images=[image],
                add_special_tokens=False,
                return_tensors="pt",
            )
            expected = result.input_ids.shape[-1]
        elif name.startswith("Phi-3"):
            expected = phi3(w, h, cfg["num_crops"])
        elif name.startswith("Phi-4"):
            expected = int(ip(images=[image], return_tensors="pt").num_img_tokens[0])
        else:
            canvas = ip(images=[image], return_tensors="pt").pixel_values.shape[-2:]
            expected = 1 + math.prod(side // 32 for side in canvas)
            if expected != ip.image_seq_length:
                raise ValueError(f"{name} changed its image sequence length")
        check((name, w, h), counter.image(w, h), expected, unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, default=ROOT / "target/verification/microsoft"
    )
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    torch.set_num_threads(1)
    print(
        {k: version(k) for k in ("transformers", "tokenizers", "torch", "torchvision")}
    )
    for name, digest in CONFIGS.items():
        model = f"microsoft/{name}"
        pin = pins[model]
        files = {"preprocessor_config.json": digest}
        if name.startswith("Fara"):
            files["tokenizer.json"] = pin["sha256"]
        if name.startswith("Fara1.5"):
            files["processor_config.json"] = NESTED
        folder = checkpoint(args, model, pin["revision"], files)
        with Counter(model) as counter:
            verify(name, folder, counter)
        print(
            model,
            pin["revision"],
            len(SIZES),
            "images",
            len(SAMPLES) if name.startswith("Phi-4") else 0,
            "audio clips",
        )


if __name__ == "__main__":
    main()
