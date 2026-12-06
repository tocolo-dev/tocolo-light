"""Replay Salesforce processor counts and Gradium decoder output lengths locally."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import transformers
from score_hosted_probes import load_source
from score_public_usage import Counter
from transformers import AutoProcessor, PocketTTSAudioTokenizerModel

SOV = "salesforce-sovereign-intelligence/SOV-Transcribe-1"
PHONON = "gradium/phonon-31m-en"
CODEC = "gradium/phonon-mimi"
SOV_REV = "505d8fae243924c0d8acdc622f7f0abab344eba3"
CODEC_REV = "33519be1a8e61c6fa00c6e154e2d38e76a367919"
SOV_FILES = {
    "processing_sovereignai_transcribe.py": "11ea543dc2a2727328d9efec93be7e8750bfdcafcf1d1b104b56aab08eea7e09",
    "configuration_sovereignai_transcribe.py": "b2eacdf70c7b309a5c22dd76da1230e101ecac7b62baaeaca3fc97baddaa52d0",
    "preprocessor_config.json": "02051956d42fbab481cba9b17d28c2019c5e15cefde01699a0253e75a130d648",
    "processor_config.json": "1d12c0f3f9db7bba54b99e9a8a58b47c6fc2458040d36a8e416a1fe1a2febbc7",
    "config.json": "9fbba9e824a3f985896ab2ef6484e7201b68c157a72af88427e6d834d64d103b",
    "chat_template.jinja": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    "tokenizer_config.json": "18c4c054b9adf3c1bdfe7d78a51922b682c6b770cfbe2b596ffc11173c750253",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
}
CODEC_FILES = {
    "config.json": "b5d77c8b310363d12a198e951cc17f94f6c8247f9b057386477d036acf2d84dd",
    "model.safetensors": "1a31d01ce2b87704baf3333a22432e449f9be61e497f8b5e107a5d9407994bdb",
}


def checkpoint(args, model, rev, files):
    folder = args.sources / model.split("/")[-1]
    for name, digest in files.items():
        url = f"https://huggingface.co/{model}/resolve/{rev}/{name}"
        data = load_source(folder / name, url, args.fetch)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected bytes for {model}/{name}")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sov_dir = checkpoint(args, SOV, SOV_REV, SOV_FILES)
    codec_dir = checkpoint(args, CODEC, CODEC_REV, CODEC_FILES)
    processor = AutoProcessor.from_pretrained(
        sov_dir, local_files_only=True, trust_remote_code=True
    )
    decoder = PocketTTSAudioTokenizerModel.from_pretrained(
        codec_dir, local_files_only=True
    ).eval()
    rng = random.Random(20261205)
    lengths = sorted(
        {0, 1, 16000, 160000}
        | {480000 * i + d for i in range(1, 5) for d in (-1, 0, 1)}
        | {rng.randrange(1, 1500000) for _ in range(20)}
    )
    positions = {}
    with Counter(SOV) as counter:
        for n in lengths:
            audio = np.random.default_rng(n).uniform(-1, 1, n).astype(np.float32)
            request = processor.apply_transcription_request(audio)
            expected = int((request.input_ids == processor.audio_token_id).sum())
            if counter.audio(n, 16000, "input")["tokens"] != expected:
                raise ValueError(f"SOV mismatch at {n} samples")
            positions[n] = expected
    decoded = {}
    with torch.inference_mode(), Counter(PHONON) as counter:
        for length in (1, 2, 3, 7, 12, 13, 24, 25, 26, 50, 124, 125, 126):
            generator = torch.Generator().manual_seed(length)
            latents = torch.randn(
                1, length, decoder.config.latent_dim, generator=generator
            )
            waveform = decoder.decode(latents).audio_values
            samples = waveform.shape[-1]
            if counter.audio(samples, 24000, "output")["tokens"] != length:
                raise ValueError(f"Phonon mismatch at {length} latent frames")
            decoded[length] = samples
    report = {
        "transformers": transformers.__version__,
        "sov_processor_revision": SOV_REV,
        "sov_samples_16000hz_to_audio_placeholders": positions,
        "phonon_decoder_revision": CODEC_REV,
        "phonon_latent_frames_to_decoded_samples_24000hz": decoded,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
