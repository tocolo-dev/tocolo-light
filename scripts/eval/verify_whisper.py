"""Count the actual processor and encoder frontend positions for one Whisper window."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from score_hosted_probes import load_source
from score_public_usage import ROOT, Counter
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

MODELS = (
    "openai/whisper-large-v2",
    "openai/whisper-large-v3",
    "openai/whisper-large-v3-turbo",
    "distil-whisper/distil-large-v3",
    "distil-whisper/distil-large-v3.5",
)
LENGTHS = (0, 1, 159, 160, 161, 319, 320, 321, 16000, 160001, 479999, 480000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    torch.set_num_threads(1)
    report = {"transformers": transformers.__version__, "models": {}}
    for model in MODELS:
        rev = pins[model]["revision"]
        directory = args.sources / model.rsplit("/", 1)[1]
        digests = {}
        for name in ("preprocessor_config.json", "config.json"):
            url = f"https://huggingface.co/{model}/resolve/{rev}/{name}"
            data = load_source(directory / name, url, args.fetch)
            digests[name] = hashlib.sha256(data).hexdigest()
        extractor = WhisperFeatureExtractor.from_pretrained(
            directory, local_files_only=True
        )
        # Only shapes matter. Use the checkpoint's full encoder configuration with no weight allocation.
        with torch.device("meta"):
            encoder = WhisperEncoder(
                WhisperConfig.from_pretrained(directory, local_files_only=True)
            )
        samples = []
        with Counter(model) as c:
            for n in LENGTHS:
                mel = extractor(
                    np.zeros(n, dtype=np.float32),
                    sampling_rate=16000,
                    return_tensors="pt",
                ).input_features
                positions = encoder.conv2(encoder.conv1(mel.to("meta"))).shape[-1]
                local = c.audio(n, 16000, "input")["tokens"]
                if local != positions or positions != encoder.max_source_positions:
                    raise ValueError(f"Mismatch for {model} at {n} samples")
                samples.append(
                    {
                        "frames": n,
                        "mel_frames": mel.shape[-1],
                        "encoder_positions": positions,
                        "local": local,
                    }
                )
        report["models"][model] = {"revision": rev, "sha256": digests, "cases": samples}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
