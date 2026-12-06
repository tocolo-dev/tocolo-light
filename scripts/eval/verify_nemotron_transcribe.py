"""Compare local audio counts with the placeholders in NVIDIA transcription requests."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import transformers
from score_public_usage import Counter
from transformers import AutoProcessor
from verify_sov_phonon import checkpoint

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
REV = "c889ab03f31f12d73b74227bc56f3d3b22ac1fa6"
FILES = {
    "config.json": "671882895b3711f93b2e88149e11271f4591680e2756976a43a2967992c946c7",
    "processor_config.json": "15976164006286516364f8c51c50c1680dec3a58d3426c157f7acd99129a1a8f",
    "tokenizer.json": "d071004cb4450d3aa31f87aab979cd09ffc99c4e709e6cf72c324346cd948d0d",
    "tokenizer_config.json": "538762e8e2efa04c90f593de555a808da4c1290f4fed4df4624423c57b9180f1",
    "chat_template.jinja": "c439e20c5565d590915ff8777c519b3ebcd3da685e677893bee56f73036eb67c",
    "alignment_tokenizer/tokenizer.json": "acb39a7390bd09acf4c224e315427faf41c16a61a692ca8781a059b040c1eb34",
    "alignment_tokenizer/tokenizer_config.json": "e03e01a813c631d270d4d3b7edf3740f5432f6d25b5b7cf23e4ab56103b0c227",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    folder = checkpoint(args, MODEL, REV, FILES)
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    torch.set_num_threads(1)
    rng = random.Random(20261205)
    lengths = sorted(
        {0, 1, 16000, 160000, 960000}
        | {
            160 * k + d
            for k in (1, 2, 7, 8, 9, 16, 17, 999, 1000, 1001)
            for d in (-1, 0, 1)
        }
        | {rng.randrange(1, 480000) for _ in range(32)}
    )
    positions = {}
    with Counter(MODEL) as counter:
        for n in lengths:
            audio = np.random.default_rng(n).uniform(-1, 1, n).astype(np.float32)
            request = processor.apply_transcription_request(audio)
            expected = int((request.input_ids == processor.audio_token_id).sum())
            if counter.audio(n, 16000, "input")["tokens"] != expected:
                raise ValueError(f"Processor mismatch for {n} samples")
            positions[n] = expected
    report = {
        "model": MODEL,
        "revision": REV,
        "transformers": transformers.__version__,
        "samples_16000hz_to_audio_placeholders": positions,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
