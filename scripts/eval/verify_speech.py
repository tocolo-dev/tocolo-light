"""Compare native Qwen3-ASR position counts with Transformers 5.26.0 on real waveforms."""

import argparse
import hashlib
import json
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import (
    Qwen3ASRFeatureExtractor,
)
from transformers.models.qwen3_asr.processing_qwen3_asr import Qwen3ASRProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
from lexcount import Counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--processor-config",
        type=Path,
        required=True,
        help="Pinned processor_config.json shared by the two checkpoints",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = args.processor_config.read_bytes()
    digest = hashlib.sha256(config).hexdigest()
    if digest != "bc0b230081b44e629dd5b9045b78495615c1831b4b9f4cffe97bd37e82a6156a":
        raise ValueError("Unexpected Qwen3-ASR processor configuration")
    extractor = Qwen3ASRFeatureExtractor.from_dict(
        json.loads(config)["feature_extractor"]
    )
    rng = random.Random(20261205)
    boundaries = (0, 1, 8000, 16000, 16160, 20480, 32000, 480000, 960000)
    sizes = sorted(
        {max(0, n + d) for n in boundaries for d in (-1, 0, 1)}
        | {rng.randint(0, 500000) for _ in range(32)}
    )
    ids = ["Qwen/Qwen3-ASR-0.6B-hf", "Qwen/Qwen3-ASR-1.7B-hf"]
    observations = {}
    with ExitStack() as stack:
        counters = [stack.enter_context(Counter(id)) for id in ids]
        for size in sizes:
            audio = (
                np.random.default_rng(size).uniform(-0.2, 0.2, size).astype(np.float32)
            )
            features = extractor(
                audio,
                sampling_rate=16000,
                padding=True,
                truncation=False,
                return_attention_mask=True,
                return_tensors="pt",
            )
            length = features.attention_mask.sum(-1)
            expected = Qwen3ASRProcessor._get_audio_token_length(None, length).item()
            for counter in counters:
                if counter.audio(size, 16000, "input") != {
                    "tokens": expected,
                    "quality": "formula",
                    "method": "qwen3_asr_audio_positions",
                }:
                    raise ValueError(f"Processor mismatch at {size} frames")
            observations[size] = expected
    report = {
        "processor_config_sha256": digest,
        "transformers": transformers.__version__,
        "model_ids": ids,
        "sample_rate": 16000,
        "single_clip_samples_to_audio_positions": observations,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
