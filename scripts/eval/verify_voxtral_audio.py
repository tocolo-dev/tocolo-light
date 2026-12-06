"""Compare Voxtral 2507 audio positions with Mistral's published audio encoder."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.audio import Audio
from mistral_common.tokens.tokenizers.mistral import load_audio_encoder
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from score_public_usage import ROOT, Counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo = "mistralai/Voxtral-Small-24B-2507"
    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())[repo]
    path = args.cache / pin["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Unexpected Voxtral checkpoint tokenizer")
    tokenizer = Tekkenizer.from_file(path)
    encoder = load_audio_encoder(tokenizer.audio, tokenizer)
    models = [repo, "voxtral-small-2507", "voxtral-small-latest"]
    # Include single-sample boundaries around complete chunks and the two
    # independently documented Scaleway examples of 13 s and 178 s.
    sizes = sorted(
        {
            n * 16000 + d
            for n in (0, 1, 13, 30, 60, 90, 178)
            for d in (-1, 0, 1)
            if n * 16000 + d >= 0
        }
    )
    rows = {}
    with ExitStack() as stack:
        counters = [stack.enter_context(Counter(model)) for model in models]
        for size in sizes:
            audio = Audio(
                np.zeros(size, dtype=np.float32), sampling_rate=16000, format="wav"
            )
            tokens = encoder.encode_audio(audio).tokens
            if tokens[0] != encoder.begin_audio_token or set(tokens[1:]) - {
                encoder.audio_token
            }:
                raise ValueError(
                    "Unexpected non-audio positions in the checkpoint's output"
                )
            expected = len(tokens) - 1
            for model, counter in zip(models, counters, strict=True):
                result = counter.audio(size, 16000, "input")
                if result != {
                    "tokens": expected,
                    "quality": "formula",
                    "method": "voxtral_2507_padded_positions",
                }:
                    raise ValueError(
                        f"Incorrect audio positions for {model} at {size} samples"
                    )
            rows[size] = expected
    report = {
        "sdk": version("mistral-common"),
        "tokenizer_sha256": pin["sha256"],
        "model_ids": models,
        "sample_rate": 16000,
        "samples_to_audio_positions": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
