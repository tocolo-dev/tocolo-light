"""Replay the Ming TTS checkpoint codec's length-changing operations on CPU."""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from score_hosted_probes import load_source

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
from lexcount import Counter

SOURCE = "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1"
CONFIGS = {
    "0.5B": "2fb0767361b3cd3f41dc9392709fc23fe5b40a39f19d70a38d04acabe991822c",
    "tiny": "751c41848f024c5774d839fd5830d624639d9d982b0f2f73128c99b80fdbd33c",
}


def backbone(config):
    # Shrink the attention/MLP widths and layer count only. Keep the original
    # frame extraction, latent dimension, patching, upsampling and ISTFT.
    return dict(
        config,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        _attn_implementation="eager",
    )


def compare(size, config, counter):
    module = importlib.import_module(
        ("audio_tokenizer" if size == "0.5B" else "ming_tiny") + ".vae_modules"
    )
    a = config.get("audio_tokenizer_config") or config["audio_config"]
    talker = config.get("ditar_config") or config["tts_config"]
    assert talker["patch_size"] == 1
    if size == "tiny":
        assert talker["conditioning_mode"] == "speaker_only"
    rate = a["sample_rate"]
    decoder_args = a["dec_kwargs"]
    decoder = module.Decoder(
        backbone(decoder_args["backbone"]),
        output_dim=decoder_args["output_dim"],
        latent_dim=decoder_args["latent_dim"],
        patch_size=a["patch_size"],
    ).eval()
    output = {}
    for n in (1, 2, 3, 4, 12, 13, 50, 125):
        latent = torch.rand(1, n, decoder_args["latent_dim"])
        pcm, _, _ = decoder.low_level_reconstruct(
            latent, stream_state=(None, None, None)
        )
        prediction = counter.audio(pcm.numel(), rate, "output")
        assert (prediction["tokens"], prediction["quality"]) == (n, "estimate")
        output[n] = pcm.numel()
    report = {"decoded_positions_to_pcm": output}
    if size == "0.5B":
        enc = a["enc_kwargs"]
        encoder = module.Encoder(
            backbone(enc["backbone"]),
            input_dim=enc["input_dim"],
            hop_size=enc["hop_size"],
            latent_dim=enc["latent_dim"],
            patch_size=a["patch_size"],
        ).eval()
        inputs = {}
        for n in sorted(
            {1, rate, 10 * rate}
            | {x + d for x in (882, 3528, 7056, 44100) for d in (-1, 0, 1)}
        ):
            params, _ = encoder(torch.rand(1, n))
            pred = counter.audio(n, rate, "input")
            assert (pred["tokens"], pred["quality"]) == (params.shape[1], "formula")
            inputs[n] = params.shape[1]
        report["input_pcm_to_positions"] = inputs
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
    ).strip()
    if sha != SOURCE:
        raise ValueError(f"Use Ming-3.0-tts at {SOURCE}")
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "audio_tokenizer", "ming_tiny"],
        cwd=args.checkout,
        check=True,
    )
    sys.path.insert(0, str(args.checkout.resolve()))
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    torch.manual_seed(20261206)
    torch.set_num_threads(2)
    result = {
        "source_revision": SOURCE,
        "packages": {k: version(k) for k in ("torch", "transformers")},
        "models": {},
    }
    for size, digest in CONFIGS.items():
        model = f"inclusionAI/Ming-3.0-tts-{size}"
        url = f"https://huggingface.co/{model}/resolve/{pins[model]['revision']}/config.json"
        data = load_source(args.sources / f"ming-{size}-config.json", url, args.fetch)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected config for {model}")
        with torch.inference_mode(), Counter(model) as counter:
            result["models"][model] = dict(
                config_sha256=digest, **compare(size, json.loads(data), counter)
            )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
