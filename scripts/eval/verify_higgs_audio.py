"""Check Higgs TTS 3 output frame counts against the checkpoint codec's decoder shape."""

import argparse
import json
from pathlib import Path

import torch
import transformers
from score_public_usage import Counter
from transformers import HiggsAudioV2TokenizerConfig, HiggsAudioV2TokenizerModel
from verify_sov_phonon import checkpoint

MODEL = "bosonai/higgs-tts-3-4b"
CODEC = "bosonai/higgs-audio-v2-tokenizer"
REVISION = "815a03f1b57dcb5ae918db415f22cd0c8a6f0f54"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    codec = checkpoint(
        args,
        CODEC,
        REVISION,
        {
            "config.json": "eefb20806f7104e77c9a5277c9df0f9bb8826b08eb1d4e8ab2b9829b6ef9fac1"
        },
    )
    model = checkpoint(
        args,
        MODEL,
        "239f63fb7b02b1aa085f98d9efae5e35cc5523e8",
        {
            "config.json": "2ead4442c079ee35c2123a5b197e126e18eccfc0bdb65d31c94767e75d7864d4"
        },
    )
    books = json.loads((model / "config.json").read_bytes())["audio_encoder_config"][
        "num_codebooks"
    ]
    config = HiggsAudioV2TokenizerConfig.from_json_file(codec / "config.json")
    lengths = {}
    # Output width depends only on the decoder graph. Meta tensors exercise
    # that graph without loading weights or synthesizing a voice.
    with torch.device("meta"), torch.inference_mode(), Counter(MODEL) as counter:
        decoder = HiggsAudioV2TokenizerModel(config).eval()
        for frames in (1, 2, 3, 7, 8, 9, 24, 25, 26, 49, 50, 51, 249, 250, 251, 1500):
            codes = torch.zeros((1, books, frames), dtype=torch.long)
            samples = decoder.decode(codes).audio_values.shape[-1]
            result = counter.audio(samples, config.sample_rate, "output")
            if result["tokens"] != frames or result["quality"] != "estimate":
                raise ValueError(f"Unexpected count for {frames} frames")
            lengths[frames] = samples
    args.output.write_text(
        json.dumps(
            {
                "codec_revision": REVISION,
                "transformers": transformers.__version__,
                "torch": torch.__version__,
                "codebooks": books,
                "sample_rate": config.sample_rate,
                "codec_frames_to_decoded_samples": lengths,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
