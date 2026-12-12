"""Check NVIDIA and Smaug checkpoint image counts and sampled video spans on CPU.

Set TOCOLO_LIBRARY to an FFI build. Use --fetch once for pinned static JSON,
then omit it to replay offline. Tested on Transformers 5.23.0, tokenizers
0.23.3, torch 2.8.0 and torchvision 0.23.0. No weights, model code or
checkpoint templates run. Cosmos and retrieval use Transformers processors.
Nano, Omni and Parse use independent geometry from the pinned sources.
Video includes visual positions and markers, excluding labels and timestamps.
"""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from score_public_usage import ROOT, Counter
from tokenizers import AddedToken, Tokenizer
from transformers import (
    PixtralImageProcessor,
    PixtralProcessor,
    PreTrainedTokenizerFast,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)
from verify_sov_phonon import checkpoint

# SHA256 of preprocessor_config.json, or processor_config.json for retrieval.
NANO_V2 = "NVIDIA-Nemotron-Nano-12B-v2-VL-BF16"
VIDEO_CONFIG = "d4a2fc1995e22d777b3fc9a1a383b69366cf22c24a816bc8f4bbea7d2017cd37"
PIXTRAL = "a06f54b1cdc97ba9f114b9fa304c554ebfd2385ddbc3ffe5247d8e3782642c34"
OMNI = "0b80e5c895052ff2d8e528eca719a6b6e39b7b1b60afb0b94553ffae948e22bc"
CONFIGS = {
    "Cosmos-Reason1-7B": "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0",
    "Cosmos-Reason2-32B": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "Llama-3.1-Nemotron-Nano-VL-8B-V1": "63ed8d1a7d866d2322cac5c73d8c3fa033a79ada289df02530ca0d16688fde8f",
    "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16": OMNI,
    "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": "d8df061082cef45cc01976435e2a7cea0e928d9fb2c5515b202f1d523bc0cf28",
    "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": OMNI,
    "abacusai/Smaug-Nemotron-3.5": OMNI,
    "abacusai/Smaug-Nemotron-3.5-NVFP4": OMNI,
    NANO_V2: "aa4323e2d68793ed8fdf0a87bdcc26344e5308819265aff98db0ceef7e2db115",
    "NVIDIA-Nemotron-Parse-2.0": "7625a9f653a66e1c60c84abecfd11e53a41afcdfbcf25a47e204361347ccf156",
    "Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16": "5b06a0684fad7b0567598f83325e2307ffef329fab5e5b745a7e51df35acb62c",
    "Nemotron-3.5-Embed-1B-BF16": PIXTRAL,
    "Nemotron-3.5-Embed-8B-BF16": PIXTRAL,
    "Nemotron-3.5-Parse": "16d54d73fc265b31f3771caf39770dc85213cae7594823ba7a6ac3f085315ada",
    "Nemotron-3.5-Rerank-1B-BF16": PIXTRAL,
    "Nemotron-3.5-Rerank-8B-BF16": PIXTRAL,
}
SIZES = [
    (28, 28),
    (28, 29),
    (64, 16),
    (65, 17),
    (400, 300),
    (512, 512),
    (724, 724),
    (725, 725),
    (1024, 512),
    (1120, 1120),
    (1121, 29),
    (1080, 1920),
    (1920, 1080),
    (1792, 1638),
    (2048, 1664),
    (2560, 1440),
]
# Exactly one sampled frame per second. Include both complete and partial pairs.
FRAMES = (1, 2, 3, 7)


def check(label, actual, n, unit="tokens", quality="formula"):
    observed = actual["tokens"], actual["unit"], actual["quality"]
    if observed != (n, unit, quality):
        raise ValueError(f"{label}: expected {n} {unit} ({quality}), got {observed}")


def page(cfg, w, h):
    # hf_nemotron_parse_processor.py shrinks height then width with the original
    # aspect ratio. hf_nemotron_parse_modeling.py groups four horizontal patches.
    rows, cols = cfg["final_size"]
    aspect = w / h
    if h > rows:
        h, w = rows, int(rows * aspect)
    if w > cols:
        w, h = cols, int(cols / aspect)
    packed = cfg.get("navit_packing", False)
    if packed:
        rows, cols = h + (-h % 16), w + (-w % 64)
    patches = torch.empty(rows // 16, cols // 16)
    positions = math.prod(patches.unfold(1, 4, 4).shape[:2]) + 1
    return positions, "tokens" if packed else "encoder_positions"


def nano(cfg, w, h, v2):
    # image_processing.py. V1 ranks by scaled coverage. V2 resolves exact
    # aspect-distance ties with the largest layout passing a half-area test.
    side, limit = cfg["image_size"], cfg["max_num_tiles"]
    layouts = [
        (n, x / (n // x))
        for n in range(1, limit + 1)
        for x in range(1, n + 1)
        if n % x == 0
    ]
    aspect, area = w / h, w * h
    if v2:
        best = min(abs(aspect - r) for _, r in layouts)
        ties = [n for n, r in layouts if abs(aspect - r) == best]
        tiles = max((n for n in ties if 2 * area > n * side**2), default=ties[0])
    else:

        def coverage(layout):
            n, r = layout
            return min(n * side**2 / area, 0.6) * min(r / aspect, aspect / r)

        tiles = max(layouts, key=coverage)[0]
    per_tile = (
        int(side // cfg.get("patch_size", 16) * cfg.get("downsample_ratio", 0.5)) ** 2
    )
    return (tiles + int(cfg["use_thumbnail"] and tiles > 1)) * per_tile, per_tile


def omni(cfg, w, h, video):
    # image_processing[_nemotron_h_omni].py. Operate in pre-shuffle patches
    # throughout. Video rounds both dimensions together. Images snap height first.
    factor = round(1 / cfg["downsample_ratio"])
    if video:
        budget = cfg.get("video_target_num_patches", 1024)
        shape = [
            max(1, round(math.sqrt(n))) for n in (budget / (w / h), budget * (w / h))
        ]
        up = [x + (-x % factor) for x in shape]
        down = [max(factor, x - x % factor) for x in shape]
        shape = up if math.prod(up) <= budget else down
    else:
        budget = cfg["max_num_patches"]
        shape = [round(x / cfg["patch_size"] + 0.5) for x in (h, w)]
        scale = min(1, math.sqrt(budget / math.prod(shape)))
        shape = [math.floor(x * scale) for x in shape]
        scale = max(1, math.sqrt(cfg["min_num_patches"] / math.prod(shape)))
        shape = [math.ceil(x * scale) for x in shape]
        for i, x in enumerate(shape):
            up = x + (-x % factor)
            shape[i] = (
                up if up * shape[1 - i] <= budget else max(factor, x - x % factor)
            )
    return torch.empty(*shape)[::factor, ::factor].numel()


def spans(name, counter, cfg, folder):
    # Count serialized marker IDs, including image start/end, independently of
    # the projection geometry. Nano V2 uses <video>, Omni reuses <image>.
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    def count(n, marker="<image>"):
        return len(
            tok.encode("<img>" + marker * n + "</img>", add_special_tokens=False)
        )

    nano_v2 = name == NANO_V2
    if nano_v2:
        # This marker exists only in tokenizer_config.json. The raw tokenizer
        # splits one <video> into three IDs and adjacent markers can merge.
        overlay = json.loads((folder / "tokenizer_config.json").read_bytes())
        token = overlay["added_tokens_decoder"]["131081"]
        tok.add_special_tokens([AddedToken(**token)])
        if tok.token_to_id("<video>") != 131081:
            raise ValueError("Unexpected Nano VL V2 video ID")
    videos = 0
    for w, h in SIZES:
        if "max_num_tiles" in cfg:
            image, frame = nano(cfg, w, h, nano_v2)
        else:
            image, frame = (omni(cfg, w, h, video) for video in (False, True))
        check((name, w, h), counter.image(w, h), count(image))
        if not nano_v2 and "max_num_tiles" in cfg:
            continue
        span = count(frame, "<video>" if nano_v2 else "<image>")
        for frames in FRAMES:
            groups = len(range(0, frames, 1 if nano_v2 else 2))
            video = counter.video(1000 * frames, fps=1, width=w, height=h)
            check((name, w, h, frames), video, groups * span, quality="estimate")
            videos += 1
    return videos


def processor_counts(name, counter, cfg, folder):
    tok = PreTrainedTokenizerFast(tokenizer_file=str(folder / "tokenizer.json"))
    pixtral = cfg["processor_class"] == "PixtralProcessor"
    if pixtral:
        ip = PixtralImageProcessor(**cfg.pop("image_processor"))
        proc = PixtralProcessor(ip, tok, **cfg)
        marker = cfg["image_token"]
    else:
        ip = Qwen2VLImageProcessor(**cfg)
        if cfg["processor_class"] == "Qwen3VLProcessor":
            proc = Qwen3VLProcessor(ip, tok, Qwen3VLVideoProcessor())
        else:
            proc = Qwen2_5_VLProcessor(ip, tok, Qwen2VLVideoProcessor())
        marker = "<|vision_start|><|image_pad|><|vision_end|>"

    def length(image, prompt):
        out = proc(
            text=prompt, images=[image], add_special_tokens=False, return_tensors="pt"
        )
        return out.input_ids.shape[-1]

    for w, h in SIZES:
        image = torch.zeros((3, h, w), dtype=torch.uint8)
        n = length(image, marker)
        check((name, w, h), counter.image(w, h), n)
        if "-Embed-" in name:
            # Bare user template moves the image first and protects literal controls.
            expected = length(image, "[IMG] 서울 [\u200cIMG] <\u200cs>")
            parts = [
                {"type": "image_dimensions", "width": w, "height": h},
                {"type": "text", "text": "서울 [IMG] <s>"},
            ]
            for content in (parts, parts[::-1]):
                result = counter.count_request(
                    {"messages": [{"role": "user", "content": content}]}
                )
                if (
                    result["total"],
                    result["breakdown"]["images"],
                    result["quality"],
                ) != (expected, n, "estimate"):
                    raise ValueError(f"{name} mixed input mismatch at {w}x{h}")
    if "-Rerank-" in name:
        # Reranking accepts text pairs. The API checks document images separately.
        prompt = "query: 부산\n\npassage: 서울 [\u200cIMG] <\u200cs>"
        n = len(tok.encode(prompt, add_special_tokens=False))
        check(name, counter.rerank_pair("부산", "서울 [IMG] <s>"), n, quality="exact")


def reject_empty_axis(name, counter, cfg):
    # Resizing to fit the canvas would leave one side at zero pixels.
    edge = (
        cfg["image_processor"]["size"]["longest_edge"]
        if "image_processor" in cfg
        else cfg["final_size"][0]
    )
    try:
        counter.image(1, edge + 1)
    except ValueError:
        return
    raise ValueError(f"{name} accepted a collapsed image axis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, default=ROOT / "target/verification/nvidia"
    )
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    torch.set_num_threads(1)
    print(
        {k: version(k) for k in ("transformers", "tokenizers", "torch", "torchvision")}
    )
    for key, digest in CONFIGS.items():
        model = key if "/" in key else f"nvidia/{key}"
        name = model.split("/", 1)[1]
        pin = pins[model]
        retrieval = any(key in name for key in ("-Embed-", "-Rerank-"))
        config = "processor_config.json" if retrieval else "preprocessor_config.json"
        files = {config: digest}
        if "Parse" not in name:
            files["tokenizer.json"] = pin["sha256"]
        if name == NANO_V2:
            files["tokenizer_config.json"] = VIDEO_CONFIG
        folder = checkpoint(args, model, pin["revision"], files)
        cfg = json.loads((folder / config).read_bytes())
        videos = 0
        with TemporaryDirectory() as cache:
            if retrieval:
                copyfile(folder / "tokenizer.json", Path(cache) / pin["sha256"])
            with Counter(model, cache=cache, exact_text=retrieval) as counter:
                if retrieval or "Parse" in name:
                    reject_empty_axis(name, counter, cfg)
                if "Parse" in name:
                    for w, h in SIZES:
                        check((name, w, h), counter.image(w, h), *page(cfg, w, h))
                elif retrieval or name.startswith("Cosmos"):
                    processor_counts(name, counter, cfg, folder)
                else:
                    videos = spans(name, counter, cfg, folder)
        print(model, pin["revision"], len(SIZES), "images", videos, "sampled videos")


if __name__ == "__main__":
    main()
