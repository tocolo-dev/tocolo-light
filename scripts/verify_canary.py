"""Replay Canary's NeMo length functions and SALM's Transformers text tokenizer."""

import argparse
import ast
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from score_hosted_probes import load_source
from score_public_usage import ROOT, Counter
from transformers import AutoTokenizer

MODEL = "nvidia/canary-qwen-2.5b"
REV = "b1469e1bba1cfe140205529c79c434ca47180960"
NEMO = "ddcb2d6935045a556329f1afa653b8d918c36479"


def upstream_length_function(args, path, digest, cls, name):
    # Run the reviewed, tensor-only length functions without importing NeMo's
    # audio augmentation, CUDA and training dependencies or loading model weights.
    url = f"https://raw.githubusercontent.com/NVIDIA/NeMo/{NEMO}/nemo/collections/asr/parts/{path}"
    data = load_source(args.sources / Path(path).name, url, args.fetch)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected NeMo source for {name}")
    module = ast.parse(data)
    body = (
        next(n.body for n in module.body if getattr(n, "name", None) == cls)
        if cls
        else module.body
    )
    fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), namespace)  # noqa: S102 — digest checked above
    return namespace[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "cache", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(
        load_source(
            args.sources / "config.json",
            f"https://huggingface.co/{MODEL}/resolve/{REV}/config.json",
            args.fetch,
        )
    )
    proc = cfg["perception"]
    pre, enc = proc["preprocessor"], proc["encoder"]
    assert enc["subsampling"] == "dw_striding" and not enc["causal_downsampling"]
    assert proc["modality_adapter"]["_target_"].endswith(".IdentityConnector")
    assert pre["sample_rate"] == 16000 and not pre.get("exact_pad", False)
    assert enc["subsampling_factor"] == 8 and enc["reduction"] is None
    mel_length = upstream_length_function(
        args,
        "preprocessing/features.py",
        "1f879ea5272430b7ec559bfd68567d1cf475a3cac0746836efd96248f6c8d236",
        "FilterbankFeatures",
        "get_seq_len",
    )
    subsample = upstream_length_function(
        args,
        "submodules/subsampling.py",
        "a7a8d1be9812a17873b980058e7d2e40721c9d0c64f70761f77b01145f8ede05",
        None,
        "calc_length",
    )
    hop = round(pre["window_stride"] * pre["sample_rate"])
    frontend = SimpleNamespace(n_fft=pre["n_fft"], stft_pad_amount=None, hop_length=hop)
    rng = random.Random(20261206)
    sizes = sorted(
        {320, 640000, 960000}
        | {
            n * hop + d
            for n in [3, 7, 8, 9, 16, 17, 999, 1000, 1001]
            for d in [-1, 0, 1]
        }
        | {rng.randrange(320, 640000) for _ in range(40)}
    )
    valid = mel_length(frontend, torch.tensor(sizes))
    positions = subsample(
        valid, all_paddings=2, kernel_size=3, stride=2, ceil_mode=False, repeat_num=3
    ).tolist()
    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())[cfg["pretrained_llm"]]
    url = f"https://huggingface.co/{cfg['pretrained_llm']}/resolve/{pin['revision']}/tokenizer_config.json"
    folder = args.sources / "qwen"
    data = load_source(folder / "tokenizer_config.json", url, args.fetch)
    if (
        hashlib.sha256(data).hexdigest()
        != "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
    ):
        raise ValueError("Unexpected Qwen tokenizer configuration")
    raw = (args.cache / pin["sha256"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError("Unexpected Qwen tokenizer")
    (folder / "tokenizer.json").write_bytes(raw)
    text = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    marker = cfg["audio_locator_tag"]
    text.add_special_tokens({"additional_special_tokens": [marker]})
    controls = [
        marker,
        marker * 2,
        "hello" + marker + "世界",
        " " + marker + "\n",
        marker.upper(),
    ]
    observed = {}
    with Counter(MODEL, cache=args.cache, exact_text=True) as counter:
        for n, expected in zip(sizes, positions, strict=True):
            actual = counter.audio(n, 16000, "input")
            if actual["tokens"] != expected or actual["quality"] != "formula":
                raise ValueError(f"Canary audio mismatch at {n}")
        for case in controls:
            expected = len(text.encode(case, add_special_tokens=False))
            if counter.text(case)["tokens"] != expected:
                raise ValueError(f"Canary locator mismatch on {case!r}")
            observed[case] = expected
    args.output.write_text(
        json.dumps(
            {
                "model": MODEL,
                "revision": REV,
                "nemo_revision": NEMO,
                "sample_rate": 16000,
                "samples_to_context_positions": dict(
                    zip(sizes, positions, strict=True)
                ),
                "locator_cases": observed,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
