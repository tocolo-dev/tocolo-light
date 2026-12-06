"""Replay valid audio encoder lengths for the pinned offline Parakeet frontends."""

import argparse
import hashlib
import json
import random
import subprocess
import tarfile
from pathlib import Path

import torch
import transformers
import yaml
from score_public_usage import ROOT, Counter
from transformers import AutoConfig, ParakeetFeatureExtractor
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder
from verify_sov_phonon import checkpoint

V2 = "nvidia/parakeet-tdt-0.6b-v2"
V3 = "nvidia/parakeet-tdt-0.6b-v3"
V3_FILES = {
    "config.json": "e747b85e1bdfd300c8b8ac63bac8dd5221f8fe9bc275b48d06c735fcd6971b6e",
    "processor_config.json": "8346a93a3b987fa1dec57a78f045cd0817d21786589a5a096b41a57a446fd1d7",
}


def nemo_config(args, pin):
    # The original tar puts its configs and tokenizer before the model weights.
    path = args.sources / "v2-prefix"
    if args.fetch and not path.exists():
        url = f"https://huggingface.co/{V2}/resolve/{pin['revision']}/parakeet-tdt-0.6b-v2.nemo"
        args.sources.mkdir(parents=True, exist_ok=True)
        prefix = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--range",
                "0-2097151",
                "--max-filesize",
                "2097152",
                "--max-time",
                "60",
                url,
            ]
        )
        path.write_bytes(prefix)
    with tarfile.open(path, mode="r|") as archive:
        tokenizer_sha = None
        for member in archive:
            if member.isfile() and member.name.endswith("_tokenizer.model"):
                tokenizer_sha = hashlib.sha256(
                    archive.extractfile(member).read()
                ).hexdigest()
            if member.name == "./model_config.yaml":
                data = archive.extractfile(member).read()
                if (
                    hashlib.sha256(data).hexdigest()
                    != "43d879d29bf1c56a029074d08eb245e7cbd83a3c0f7798004eb2de2a38885c11"
                    or tokenizer_sha != pin["sha256"]
                ):
                    raise ValueError("Unexpected NVIDIA v2 archive members")
                return yaml.safe_load(data)
    raise ValueError("Missing original v2 model configuration")


def nemo_positions(config, lengths):
    # Measure time-axis tensor shapes through the centered STFT and the three
    # strided convolutions in the checkpoint's non-causal NeMo dw_striding path.
    pre = config["preprocessor"]
    enc = config["encoder"]
    assert config["nemo_version"] == "2.4.0rc0"
    assert enc["subsampling"] == "dw_striding" and not enc["causal_downsampling"]
    assert enc["subsampling_factor"] == 8 and not pre.get("exact_pad", False)
    sr = pre["sample_rate"]
    window = torch.hann_window(round(pre["window_size"] * sr), periodic=False)
    conv = torch.nn.Conv1d(1, 1, 3, stride=2, padding=1, device="meta")
    counts = {}
    for n in lengths:
        try:
            spectrum = torch.stft(
                torch.zeros(n),
                pre["n_fft"],
                hop_length=round(pre["window_stride"] * sr),
                win_length=len(window),
                window=window,
                center=True,
                return_complex=True,
            )
        except RuntimeError:
            if n > pre["n_fft"] // 2:
                raise
            counts[n] = None
            continue
        axis = torch.empty(1, 1, spectrum.shape[-1], device="meta")
        for _ in range(3):
            axis = conv(axis)
        counts[n] = axis.shape[-1]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    config = nemo_config(args, pins[V2])
    folder = checkpoint(args, V3, pins[V3]["revision"], V3_FILES)
    extractor = ParakeetFeatureExtractor.from_pretrained(folder, local_files_only=True)
    with torch.device("meta"):
        encoder = ParakeetEncoder(
            AutoConfig.from_pretrained(folder, local_files_only=True).encoder_config
        )
    rng = random.Random(20261206)
    lengths = sorted(
        {0, 1, 255, 256, 257, 960000}
        | {
            160 * k + d
            for k in (1, 7, 8, 9, 16, 17, 100, 999, 1000, 1001)
            for d in (-1, 0, 1)
        }
        | {rng.randrange(257, 480000) for _ in range(32)}
    )
    reference = {V2: nemo_positions(config, lengths), V3: {}}
    for n in lengths:
        mel = extractor(torch.zeros(n), sampling_rate=16000, return_tensors="pt")
        mask = encoder._get_output_attention_mask(mel.attention_mask)
        reference[V3][n] = int(mask.sum())
    for model, counts in reference.items():
        with Counter(model) as counter:
            for n, expected in counts.items():
                try:
                    actual = counter.audio(n, 16000, "input")["tokens"]
                except ValueError:
                    if expected is not None:
                        raise
                    continue
                if actual != expected:
                    raise ValueError(
                        f"{model} at {n} samples yielded {actual}, expected {expected}"
                    )
    report = {
        "transformers": transformers.__version__,
        "torch": str(torch.__version__),
        "v2_nemo_config_version": config["nemo_version"],
        "checkpoint_revisions": {m: pins[m]["revision"] for m in reference},
        "samples_16000hz_to_valid_encoder_positions": reference,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
