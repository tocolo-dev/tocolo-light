"""Compare single-clip encoder lengths and audio prompt spans with Tocolo on CPU.

Set TOCOLO_LIBRARY to the ffi build. Use --fetch once for the pinned JSON
files, then omit it for offline replays. Audio Flamingo checkpoints carry
NVIDIA's OneWay Noncommercial terms. No weights or remote code are used.
Reference environment: Transformers 5.23.0, tokenizers 0.23.3 and torch 2.8.0.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from score_public_usage import ROOT, Counter
from transformers import AutoConfig, AutoProcessor
from transformers.models.nemotron3_5_asr.modeling_nemotron3_5_asr import (
    Nemotron3_5AsrPreTrainedModel,
)
from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import (
    NemotronAsrStreamingEncoder,
)
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder
from verify_sov_phonon import checkpoint

# SHA256 in FILES order. Model revisions and tokenizer digests follow the catalog.
FILES = ("processor_config.json", "config.json", "tokenizer_config.json")
PINS = {
    "nvidia/nemotron-3.5-asr-streaming-0.6b": [
        "ec47870f1091ea4f25539208387b45b902c92d0e3f997a30061ef88f73437ab0",
        "62d186fd91f518e00e7867500f1f5819225e8ee95ea3e21b546514bf2048e845",
        "5c641c5b3f50702a60082690d27c1ce7fcb5a92c4a624793bcae0f21eda3d6e0",
    ],
    "microsoft/VibeVoice-ASR-HF": [
        "918e2554dde40a1558a2c9c5f1ae4e077b594c00c14276f776ad67c73a2eb6a6",
        "89e5f9e4932e72cd8ace355e80b8c5c0e4ac6f6a92e97bf47e8b8ffdca1035e0",
        "64029a57ca4f977c2f50fe95dda323a923d4b5f9e31836257610c0362c8e683c",
    ],
    "nvidia/canary-1b-v2": [
        "07936c62f5d52898d05fc0c78b632121413cebc35e194432c7230196f3638e4a",
        "e6818410f7dd0a460a4f09324d5fb4ec76b64410416e1ce172e06658335b2aa2",
        "82126b51f23a52cfe5a9be05cf15d9b30e454693a72d1ed6f0a43f9292975843",
    ],
    "nvidia/nemotron-speech-streaming-en-0.6b": [
        "cf35efc9abdd0963db7e96967f8a91d9c8243803b9f6bbd900aa936ee3ce42f3",
        "dffe850bc79ad2b0f8117804502b24d2c4a445aafbed4c1e40f8d78e0cb44065",
        "0665bee664daf39a155e5ee013bb1d885c58b4901994abc07b9a6b3904cce132",
    ],
    "nvidia/audio-flamingo-3-hf": [
        "0fda61e0f2a823aa5a1f0dd0ded8d0ced97ed0861ecaf9072c5b50758de5c23a",
        "547254e919aad4846ddd90340f30a9a935c3c4d033fead9cc1121ecdd3b13ef7",
        "09a07bd13014f7bc894cab10bd750ad9b7a52daf1061df5a3fd63000de9d8772",
    ],
    "nvidia/audio-flamingo-next-hf": [
        "df7e04e74cd72f3e670aa0ddaf14a264efcf3f1cc5303f7fbc29b5837766c91f",
        "27f364f9036ef28c21cfaf5b3792944a28cdef0529e39d0f3fc17ad51306a713",
        "9e87d2dc44cd224d343b54b9236fc9bd7cb67bee716625d6ba1d82586cce7809",
    ],
}
ENCODERS = {
    "nvidia/nemotron-3.5-asr-streaming-0.6b": Nemotron3_5AsrPreTrainedModel,
    "nvidia/nemotron-speech-streaming-en-0.6b": NemotronAsrStreamingEncoder,
    "nvidia/canary-1b-v2": ParakeetEncoder,
}
SAMPLES = [
    320,
    321,
    1280,
    1439,
    1440,
    1599,
    1600,
    3200,
    3201,
    16000,
    24000,
    479999,
    480000,
    480001,
    480320,
    480321,
]


def verify(model, folder):
    flags = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(folder, **flags)
    rate = processor.feature_extractor.sampling_rate
    encoder = ENCODERS.get(model)
    if encoder:
        # Only the model's mask-length helper is needed. It reads the
        # subsampling settings from the config and requires no weights.
        config = SimpleNamespace(config=AutoConfig.from_pretrained(folder, **flags))
        unit = "encoder_positions"
        kwargs = {}
    else:
        unit = "placeholders"
        span = processor.audio_token
        if model == "microsoft/VibeVoice-ASR-HF":
            # The template supplies the acoustic delimiters. Duration is text.
            span = processor.audio_bos_token + span + processor.audio_eos_token
        kwargs = {"text": span}

    with Counter(model) as counter:
        for samples in SAMPLES:
            batch = processor(
                audio=[np.zeros(samples, dtype=np.float32)],
                sampling_rate=rate,
                return_tensors="pt",
                **kwargs,
            )
            if encoder:
                valid = batch.attention_mask.sum(-1)
                expected = encoder._get_subsampling_output_length(config, valid).item()
            else:
                expected = batch.input_ids.shape[-1]
            got = counter.audio(samples, rate, "input")
            if (got["tokens"], got["unit"], got["quality"]) != (
                expected,
                unit,
                "formula",
            ):
                raise ValueError(
                    f"{model}, {samples} samples expected {expected} {unit}, got {got}"
                )
    print(model, rate, "Hz", len(SAMPLES), "clips", unit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, default=ROOT / "target/verification/speech-inputs"
    )
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    torch.set_num_threads(1)
    print({k: version(k) for k in ("transformers", "tokenizers", "torch")})
    for model, digests in PINS.items():
        pin = pins[model]
        files = dict(zip(FILES, digests, strict=True))
        files["tokenizer.json"] = pin["sha256"]
        verify(model, checkpoint(args, model, pin["revision"], files))


if __name__ == "__main__":
    main()
