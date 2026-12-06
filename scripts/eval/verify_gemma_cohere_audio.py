"""Replay four offline speech processors on the same waveforms, without model weights."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import transformers
from score_public_usage import ROOT, Counter
from transformers import AutoProcessor, CohereAsrFeatureExtractor, ParakeetEncoderConfig
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder
from verify_sov_phonon import checkpoint

GEMMA = {
    "google/gemma-4-E2B-it": (
        "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
        "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
        "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    ),
    "google/gemma-4-E4B-it": (
        "33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4",
        "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
        "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    ),
    "google/gemma-4-12B-it": (
        "478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9",
        "6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9",
        "a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9",
    ),
}
COHERE = "CohereLabs/cohere-transcribe-03-2026"


def gemma_counts(args, model, lengths, pin):
    configs = dict(
        zip(
            ("config.json", "processor_config.json", "tokenizer_config.json"),
            GEMMA[model],
            strict=True,
        )
    )
    folder = checkpoint(
        args, model, pin["revision"], {**configs, "tokenizer.json": pin["sha256"]}
    )
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    counts = {}
    for length in lengths:
        inputs = processor(
            text=processor.audio_token,
            audio=[np.zeros(length, dtype=np.float32)],
            return_tensors="pt",
        )
        counts[length] = int((inputs.input_ids == processor.audio_token_id).sum())
    return counts


def cohere_counts(args, lengths):
    folder = checkpoint(
        args,
        "evewashere/cohere-transcribe-03-2026-ungated",
        "29b9036c65620e1a148127c6147543b52358da6a",
        {
            "config.json": "5de7e586cec6d8f51225c8d5fe17a56a3043dda9af8c42f9cb01dd545905eb18"
        },
    )
    config = json.loads((folder / "config.json").read_bytes())
    pre = config["preprocessor"]
    sr = pre["sample_rate"]
    extractor = CohereAsrFeatureExtractor(
        sampling_rate=sr,
        feature_size=pre["features"],
        n_fft=pre["n_fft"],
        hop_length=round(sr * pre["window_stride"]),
        win_length=round(sr * pre["window_size"]),
        max_audio_clip_s=config["max_audio_clip_s"],
        overlap_chunk_second=config["overlap_chunk_second"],
    )
    assert (
        config["encoder"]["subsampling"] == "dw_striding"
        and not config["encoder"]["causal_downsampling"]
    )
    with torch.device("meta"):
        encoder = ParakeetEncoder(
            ParakeetEncoderConfig(
                subsampling_factor=config["encoder"]["subsampling_factor"]
            )
        )
    counts = {}
    for length in lengths:
        features = extractor(torch.zeros(length), sampling_rate=sr, return_tensors="pt")
        # The length-only entry point accepts exactly one upstream chunk.
        if len(features.audio_chunk_index) == 1:
            counts[length] = int(
                encoder._get_output_attention_mask(features.attention_mask).sum()
            )
        else:
            counts[length] = None
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = random.Random(20261206)
    lengths = sorted(
        {0, 1, 960000}
        | {
            n + d
            for n in (160, 320, 640, 800, 1280, 1440, 16000, 160000, 480000, 560000)
            for d in (-1, 0, 1)
        }
        | {rng.randrange(2, 560000) for _ in range(32)}
    )
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    report = {
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "checkpoints": {},
    }
    for model in (*GEMMA, COHERE):
        counts = (
            cohere_counts(args, lengths)
            if model == COHERE
            else gemma_counts(args, model, lengths, pins[model])
        )
        outside_window = {}
        if model == "google/gemma-4-12B-it":
            # Google documents a 30 s limit. The unified feature extractor can still
            # emit a sequence beyond that limit, unlike the two conformer variants.
            outside_window = {n: value for n, value in counts.items() if n > 480000}
            counts.update(dict.fromkeys(outside_window))
        with Counter(model) as counter:
            for n, expected in counts.items():
                try:
                    actual = counter.audio(n, 16000, "input")
                except ValueError as error:
                    if expected is not None or "invalid input" not in str(error):
                        raise
                    continue
                if actual["tokens"] != expected or actual["quality"] != "formula":
                    raise ValueError(
                        f"{model} at {n} samples: {actual}, expected {expected}"
                    )
        report["checkpoints"][model] = {
            "revision": pins[model]["revision"],
            "samples_to_positions": counts,
        }
        if outside_window:
            report["checkpoints"][model]["processor_positions_beyond_model_limit"] = (
                outside_window
            )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
