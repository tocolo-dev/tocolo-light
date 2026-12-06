"""Replay MiMo checkpoint audio patch positions and public hosted text measurements."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torchaudio
from score_hosted_probes import diagnostic_texts, load_source, measured_counts, score
from score_public_usage import ROOT, Counter

SGLANG_REV = "9930a293ee2bfc0ee0c0f76726a7f4b611420687"
SGLANG_URL = f"https://raw.githubusercontent.com/sgl-project/sglang/{SGLANG_REV}/python/sglang/srt/multimodal/processors/mimo_audio.py"
SGLANG_SHA = "a5b82934dd6d1e37aae71c85d533107cdd05bd6a4dd8486bf483bcbc4a86b281"
PROBE_SHA = "c7c8ab7f78a660f5986c5c6237cfbc1ad5321bb46cd281672eec71f566b78bf5"
MODELS = ("XiaomiMiMo/MiMo-V2.6-Flash-RL", "XiaomiMiMo/MiMo-V2.6-Pro-RL")
ROUTES = ("mimo-v2.6-flash", "mimo-v2.6-pro", "mimo-v2.6-pro-ultraspeed")


def audio_reference(source):
    # Load the two reviewed upstream methods without importing the GPU serving stack.
    if hashlib.sha256(source).hexdigest() != SGLANG_SHA:
        raise ValueError("Unexpected SGLang reference source")
    cls = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "MiMoAudioPipeline"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"compute_audio_token_len", "build_audio_placeholder_ids"}
    ]
    namespace = {"math": math}
    exec(  # noqa: S102 - reviewed methods from the SHA-256-pinned source above
        compile(ast.Module(methods, type_ignores=[]), "mimo_audio.py", "exec"),
        namespace,
    )
    return namespace["compute_audio_token_len"], namespace[
        "build_audio_placeholder_ids"
    ]


def check_audio(model, config, reference):
    count_length, placeholder_ids = reference
    settings = SimpleNamespace(**config)
    rate = settings.audio_sampling_rate
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=rate,
        n_fft=settings.audio_nfft,
        win_length=settings.audio_window_size,
        hop_length=settings.audio_hop_length,
        n_mels=settings.audio_n_mels,
        f_min=settings.audio_fmin,
        f_max=settings.audio_fmax,
        power=1.0,
        center=True,
    )
    lengths = sorted(
        {0, 1, 239, 240, 479, 480, 481, 24000, 240000, 1440000}
        | {3840 * i + d for i in (1, 2, 3, 7, 31, 125) for d in (-1, 0, 1)}
    )
    positions = {}
    with Counter(model) as c:
        for n in lengths:
            try:
                frames = mel(torch.zeros(n)).shape[-1]
            except RuntimeError:
                if n > settings.audio_nfft // 2:
                    raise
                try:
                    c.audio(n, rate, "input")
                except ValueError as e:
                    if "invalid input" not in str(e):
                        raise
                else:
                    raise ValueError(
                        f"Native counter accepted {n} samples rejected by the frontend"
                    )
                positions[n] = None
                continue
            markers = placeholder_ids(settings, count_length(settings, frames))
            expected = markers.count(settings.audio_token_id)
            actual = c.audio(n, rate, "input")
            if actual["quality"] != "formula" or actual["tokens"] != expected:
                raise ValueError(f"Position mismatch for {model} at {n} samples")
            positions[n] = expected
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reference = audio_reference(
        load_source(args.sources / "mimo_audio.py", SGLANG_URL, args.fetch)
    )
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    report = {
        "sglang_revision": SGLANG_REV,
        "torchaudio": torchaudio.__version__,
        "checkpoints": {},
        "hosted_text": {},
    }
    for model in MODELS:
        rev = pins[model]["revision"]
        url = f"https://huggingface.co/{model}/resolve/{rev}/config.json"
        raw = load_source(
            args.sources / (model.split("/")[1] + ".config.json"), url, args.fetch
        )
        report["checkpoints"][model] = {
            "revision": rev,
            "config_sha256": hashlib.sha256(raw).hexdigest(),
            "samples_to_positions": check_audio(
                model, json.loads(raw)["processor_config"], reference
            ),
        }
    samples = diagnostic_texts(
        args.sources,
        json.loads((ROOT / "tests/fixtures/hosted_probe_sources.json").read_bytes()),
        args.fetch,
    )
    with Counter("gpt-4o") as counter:
        baseline = [counter.text(t)["tokens"] for t in samples.values()]
    for model in ROUTES:
        spec = {"route": "xiaomi/" + model, "date": "2026-10-05", "sha256": PROBE_SHA}
        observations = measured_counts(
            model, spec, args.sources, samples, baseline, args.fetch
        )
        with Counter(model, cache=args.cache) as counter:
            method = counter.text("")["method"]
            if "missing_asset" in method:
                raise ValueError("MiMo text tokenizer missing from cache")
            estimated = [counter.text(t)["tokens"] for t in samples.values()]
        report["hosted_text"][model] = {
            "source": "YFarmX AI Fingerprinting",
            **spec,
            "method": method,
            "native": score(samples, estimated, observations),
            "generic": score(samples, baseline, observations),
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
