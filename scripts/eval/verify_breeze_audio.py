"""Run the Breeze TTS 2 reference codec graph and compare native PCM counts."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Config,
)
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Model,
)
from score_hosted_probes import load_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from lexcount import Counter

MODEL = "BreezeBlue/Breeze-TTS-2"
REVISION = "3e28c5151381a722f1d8661b4118c298caa77aa4"
DIGEST = "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.sources / "breeze-audio_tokenizer_config.json"
    url = (
        f"https://huggingface.co/{MODEL}/resolve/{REVISION}/audio_tokenizer/config.json"
    )
    if hashlib.sha256(load_source(path, url, args.fetch)).hexdigest() != DIGEST:
        raise ValueError("Changed Breeze codec configuration")
    config = Qwen3TTSTokenizerV2Config.from_json_file(path)
    torch.set_num_threads(2)
    torch.manual_seed(20261206)
    # Tensor lengths depend on convolution strides, masks and decoder cropping.
    # Random weights exercise these operations without downloading any model weights.
    with torch.inference_mode(), Counter(MODEL) as counter:
        codec = Qwen3TTSTokenizerV2Model(config).eval()
        sizes = sorted(
            {1, 24000, 240000}
            | {n + d for n in (1920, 3840, 9600, 24000) for d in (-1, 0, 1)}
        )
        encoded, decoded = {}, {}
        for samples in sizes:
            clip = torch.rand(1, samples) * 0.1
            mask = torch.ones_like(clip, dtype=torch.long)
            codes = codec.encode(clip, padding_mask=mask).audio_codes[0]
            positions, books = codes.shape
            result = counter.audio(samples, 24000, "input")
            if books != 16 or (result["tokens"], result["quality"]) != (
                positions,
                "formula",
            ):
                raise ValueError(f"Input mismatch at {samples} samples")
            encoded[samples] = positions
            if positions not in decoded:
                pcm = codec.decode(codes.unsqueeze(0)).audio_values[0]
                result = counter.audio(pcm.numel(), 24000, "output")
                if (result["tokens"], result["quality"]) != (positions, "estimate"):
                    raise ValueError(f"Output mismatch at {positions} positions")
                decoded[positions] = pcm.numel()
    report = {
        "model": MODEL,
        "revision": REVISION,
        "config_sha256": DIGEST,
        "packages": {k: version(k) for k in ("qwen-tts", "transformers", "torch")},
        "codebooks": 16,
        "sample_rate": 24000,
        "pcm_samples_to_encoder_positions": encoded,
        "codec_positions_to_decoded_samples": decoded,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
