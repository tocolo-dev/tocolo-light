"""Build a finite allowlist from the pinned catalog. Never infer arbitrary suffixes."""

import argparse
import io
import json
import os
import subprocess

from profiles import BASE, PROFILES, REF, ROOT
from reference import copy_assets, oracle

# Different artifact hashes, empirically similar text counts. Check these
# against development rows with --verify. This does not assert token parity.
NEIGHBOURS = {
    "gemma4": [
        "google/gemma-4-E4B-it",
        "google/gemma-4-E2B-it",
        "google/gemma-4-12B-it",
    ],
    "qwen3": [
        "Qwen/QwQ-32B",
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "Qwen/Qwen3-Coder-480B-A35B-Instruct",
        "Qwen/Qwen3-Coder-Next",
        "Qwen/Qwen3-Embedding-8B",
        "Qwen/Qwen3-Embedding-0.6B",
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    ],
    "qwen3.5": ["Qwen/Qwen3.8-27B"],
    "llama3": [
        "meta-llama/Llama-3.3-70B-Instruct",
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    ],
    "deepseek": [
        "deepseek-ai/DeepSeek-R1",
        "deepseek-ai/DeepSeek-V3.2",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseek-ai/DeepSeek-V4-Pro",
    ],
    "mistral": [
        "mistralai/Mistral-Large-3-675B-Instruct-2512",
        "mistralai/Ministral-3-14B-Instruct-2512",
        "mistralai/Mistral-Nemo-Instruct-2407",
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    ],
    "mistral-legacy": ["mistralai/Mixtral-8x7B-Instruct-v0.1"],
    "command-a": ["command-r-08-2024", "command-r-plus-08-2024"],
}

# Verified upstream models whose backend is proxy/inferred/reference or whose
# tokenizer artifact belongs to an existing family series (never unrelated
# WordPiece/Whisper/third-party vocabularies, which stay on universal).
CATALOG_EXTENSIONS = {
    "o200k": [
        "gpt-6-astra-healthcare",
        "gpt-6-luna-healthcare",
        "gpt-6.1-sol-healthcare",
        "gpt-6.1-terra-healthcare",
        "gpt-6.2-astra-healthcare",
        "gpt-6.2-sol-healthcare",
        "gpt-6.3-astra-healthcare",
        "gpt-audio-1.5",
        "gpt-audio-mini",
        "gpt-daybreak-blue-latest",
        "gpt-daybreak-red-latest",
        "gpt-realtime",
        "gpt-realtime-1.5",
        "gpt-realtime-2",
        "gpt-realtime-2.1",
        "gpt-realtime-2.1-mini",
        "gpt-realtime-mini",
        "amazon.nova-lite-v1:0",
        "amazon.nova-micro-v1:0",
        "amazon.nova-pro-v1:0",
        "microsoft/Phi-4-mini-instruct",
        "microsoft/Phi-4-mini-reasoning",
        "microsoft/Phi-4-multimodal-instruct",
    ],
    "cl100k": [
        "microsoft/phi-4",
        "microsoft/Phi-4-reasoning",
        "microsoft/Phi-4-reasoning-plus",
    ],
    "gemma3": [
        "gemini-2.5-flash-preview-tts",
        "gemini-3.8-flash-lite-tts",
        "gemini-3.8-flash-tts",
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-transcribe-1",
        "gemini-transcribe-live-1",
    ],
    "gemma4": [
        "gemini-3.5-live-translate-preview",
        "gemini-3.5-transcribe",
        "gemini-3.5-transcribe-live",
        "gemini-3.5-transcribe-live-preview",
        "gemini-3.5-transcribe-preview",
        "google/embeddinggemma-2",
    ],
    "gemini4": [
        "gemini-4-live",
        "gemini-4-live-translate",
    ],
    "llama3": [
        "nvidia/Llama-3.1-Nemotron-Nano-VL-8B-V1",
        "nvidia/Llama3-ChatQA-1.5-8B",
    ],
    "llama4": [
        "meta-models/Muse-Glimmer-30B",
        "muse-voice-transcribe-1.0",
    ],
    "qwen3": [
        "qwen-audio-3.0-realtime-flash",
        "qwen-audio-3.0-realtime-plus",
        "qwen-audio-3.1-asr-flash",
        "qwen-audio-3.1-realtime-flash",
        "qwen-audio-3.1-realtime-plus",
        "qwen-audio-3.1-tts-next",
        "qwen-max",
        "qwen3-omni-flash",
        "qwen3-omni-flash-realtime-2025-09-15",
        "Qwen/Qwen3-ASR-0.6B-hf",
        "Qwen/Qwen3-ASR-1.7B-hf",
        "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
        "Alibaba-NLP/gte-Qwen2-7B-instruct",
        "microsoft/Fara-7B",
    ],
    "qwen3.5": [
        "qwen3.5-omni-flash-realtime",
        "qwen3.5-omni-plus-realtime",
        "qwen3.8-omni-flash-realtime",
        "athrael-soju/ColQwen3.5-4.5B-v4",
        "vultr/VultronRetrieverPrime-Qwen3.5-8B-v2",
    ],
    "mistral-legacy": [
        "mistral-embed",
    ],
    "mistral": [
        "mistralai/Devstral-2-123B-Instruct-2512",
        "mistralai/Devstral-Small-2-24B-Instruct-2512",
        "mistralai/Magistral-Small-2509",
        "magistral-medium-latest",
        "mistralai/Mistral-Multimodal-Embed-1B",
        "mistralai/Shieldstral-1.0-3B",
        "mistralai/Voxtral-Small-24B-2507",
        "mistralai/Voxtral-4B-TTS-2603",
        "voxtral-mini-tts-2603",
        "voxtral-small-2507",
        "voxtral-small-latest",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "nvidia/nemotron-3.5-content-safety",
        "nvidia/Nemotron-3-Embed-1B-BF16",
        "nvidia/Nemotron-3-Embed-8B-BF16",
        "nvidia/Nemotron-3.5-Embed-1B-BF16",
        "nvidia/Nemotron-3.5-Embed-8B-BF16",
        "nvidia/Nemotron-3.5-Rerank-1B-BF16",
        "nvidia/Nemotron-3.5-Rerank-8B-BF16",
        "nvidia/Nemotron-Cascade-2-30B-A3B",
        "abacusai/Smaug-Nemotron-3.5",
        "abacusai/Smaug-Nemotron-3.5-NVFP4",
    ],
    "minimax": [
        "MiniMax-M3",
        "MiniMaxAI/MiniMax-M3",
        "MiniMax-M3.1-Flash",
        "MiniMaxAI/MiniMax-M3.1-Flash",
        "MiniMax-M4",
    ],
    "command-a": [
        "c4ai-aya-vision-32b",
        "command-a-vision-07-2025",
        "tiny-aya-earth",
        "tiny-aya-fire",
        "tiny-aya-global",
        "tiny-aya-water",
        "CohereLabs/cohere-transcribe-03-2026",
    ],
    "command-a-plus": [
        "CohereLabs/command-a-plus-05-2026-bf16",
        "CohereLabs/North-Mini-Code-1.0",
    ],
    "glm4": [
        "glm-4-32b-0414-128k",
    ],
}
SHORTCUTS = {
    "o200k": ["o200k_base", "o200k_harmony", "gpt", "openai"],
    "cl100k": ["cl100k_base", "gpt-4-turbo", "openai/gpt-4-turbo"],
    "claude-legacy": [
        "claude-3-5-sonnet",
        "claude-3-7-sonnet",
        "claude-sonnet-4",
        "claude-opus-4",
    ],
    "claude-modern": ["claude", "anthropic"],
    "llama3": ["llama-3", "llama-3.1", "llama-3.3"],
    "llama4": ["llama-4", "llama", "meta"],
    "gemma3": ["gemma-3", "gemini-2.5", "gemini-3"],
    "gemma4": ["gemma-4", "gemma"],
    "gemini4": ["gemini-4", "gemini", "google"],
    "qwen3": ["qwen2.5", "qwen-3"],
    "qwen3.5": ["qwen3.8"],
    "qwen4": ["qwen-4", "qwen"],
    "deepseek": [
        "deepseek-v3",
        "deepseek-v4",
        "deepseek-r1",
        "deepseek-chat",
        "deepseek-reasoner",
    ],
    "kimi": ["moonshot"],
    "glm4": ["glm-4"],
    "glm5": ["glm-5", "glm"],
    "grok": ["xai"],
    "command-a-plus": ["command", "cohere"],
}


def verify(assets):
    import numpy as np

    path = ROOT / "target/lab/train"
    sources = [
        (family, model, "exact") for family, ids in NEIGHBOURS.items() for model in ids
    ]
    copy_assets(assets, sources)
    groups = json.loads((path / "groups.json").read_bytes())
    rows = [
        i for i, group in enumerate(groups) if group[0] == "dev" or group[1] == "mono"
    ]
    docs = (path / "texts.jsonl").read_bytes().splitlines(keepends=True)
    payload = b"".join(docs[i] for i in rows)
    output = ROOT / "target/lab/nearby.tsv"
    with output.open("wb") as out:
        subprocess.run(
            oracle(sources),
            input=payload,
            stdout=out,
            check=True,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
        )
    refs = np.loadtxt(path / "labels.tsv")[rows]
    related = np.loadtxt(output)
    names = [p[0] for p in PROFILES]
    for j, (family, model, _) in enumerate(sources):
        wape = (
            np.abs(related[:, j] - refs[:, names.index(family)]).sum()
            / related[:, j].sum()
        )
        print(f"{model} -> {family}: {wape:.4%}")
        if wape > 0.001:
            raise SystemExit(f"Review the route for {model}")


def generate(*, check=False):
    models = {m["id"]: m for m in json.loads((REF / "data/models.json").read_bytes())}
    pins = json.loads((REF / "data/artifacts.json").read_bytes())

    def digest(name):
        return pins[models[name]["artifact"]]["sha256"]

    hashes = {}

    def register_digest(model, family):
        other = hashes.setdefault(digest(model), family)
        if other != family:
            raise ValueError(f"Conflicting artifact routes for {model}: {other}, {family}")

    for family, model, _ in PROFILES:
        if models[model].get("artifact"):
            register_digest(model, family)
    for family, ids in NEIGHBOURS.items():
        for model in ids:
            register_digest(model, family)
    mapping = {}
    keys = [p[0] for p in PROFILES]
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Expected unique, nonempty profile list")

    def register(name, family):
        if (not name or not name.isascii() or not name.isprintable()
                or '"' in name or "\\" in name or family not in keys):
            raise ValueError(f"Invalid catalog route {name!r} for {family!r}")
        other = mapping.setdefault(name.lower(), family)
        if other != family:
            raise ValueError(f"Conflicting routes for {name}: {other}, {family}")

    for family in keys:
        register(family, family)
        for name in SHORTCUTS.get(family, []):
            register(name, family)
    explicit = {
        mid: fam for fam, ids in CATALOG_EXTENSIONS.items() for mid in ids
    }
    missing_explicit = [mid for mid in explicit if mid not in models]
    if missing_explicit:
        raise ValueError(f"Unknown CATALOG_EXTENSIONS IDs: {missing_explicit}")
    included = []
    for name, row in models.items():
        backend = row["backend"]
        if backend == "cl100k_base":
            family = "cl100k"
        elif backend in ("o200k_base", "measured_o200k"):
            family = "o200k"
        elif backend == "claude":
            modern = name.startswith(
                (
                    "claude-opus-4-7",
                    "claude-opus-4-8",
                    "claude-opus-5",
                    "claude-sonnet-5",
                    "claude-fable-5",
                    "claude-haiku-5",
                )
            )
            family = "claude-modern" if modern else "claude-legacy"
        elif name in ("grok-4.5", "grok-4.6", "grok-4.7"):
            family = "grok"
        elif row.get("artifact") and digest(name) in hashes:
            family = hashes[digest(name)]
        elif name in explicit:
            family = explicit[name]
        else:
            continue
        included.append(name)
        register(name, family)
        if "/" not in name and row["provider"] in (
            "openai",
            "anthropic",
            "google",
            "xai",
        ):
            register(row["provider"] + "/" + name, family)

    with io.StringIO() as out:
        out.write(
            "// Generated by lab/catalog.py. Stable zero-based profile indices.\n"
        )
        out.write(f"pub(crate) const NAMES: [&str; {len(keys)}] = [\n")
        out.writelines(f'    "{key}",\n' for key in keys)
        out.write(
            "];\n\n#[rustfmt::skip]\npub(crate) static ALIASES: &[(&str, u8)] = &[\n"
        )
        for name, family in sorted(mapping.items()):
            out.write(f'    ("{name}", {keys.index(family)}),\n')
        out.write("];\n")
        rust = out.getvalue().encode("utf-8")
    with io.StringIO() as out:
        out.write(f"""# Model Routing

Tocolo Light ships **{len(keys)} calibrated model families** plus the model-agnostic
**`universal`** frontier median (`Profile::Universal`). The exact lookup table
covers {len(included)} IDs in Tocolo's pinned model catalog
(`{BASE}`) via {len(mapping)} exact spellings (family
names, 1-word provider shorthands, and provider prefixes).

## Resolution Modes

1. **Zero-argument `universal` default**: calling `tokens(text)` or
   `estimate(text)` (or passing `"universal"` / `"auto"`) scores against the
   build-time median of 10 frontier families — **7.56%** Exact-19 / **8.89%**
   All-26 WAPE on held-out `policy19/everyday` (versus 34.20% for `chars / 4`).
2. **Strict resolution (`Estimator::new`)**: case-insensitive exact match on
   any full model ID, family name, `"universal"`/`"auto"`, or 1-word shorthand
   (`"gpt"`, `"openai"`, `"claude"`, `"anthropic"`, `"gemini"`, `"google"`,
   `"gemma"`, `"llama"`, `"meta"`, `"qwen"`, `"deepseek"`, `"mistral"`,
   `"grok"`, `"xai"`, `"glm"`, `"kimi"`, `"moonshot"`, `"minimax"`,
   `"cohere"`, `"command"`). Rejects unknown strings.
3. **Flexible resolution (`Estimator::for_model` / CLI `--loose`)**: tries
   strict match first, then strips provider prefixes and matches family prefixes
   for unreleased snapshots (e.g., `"gpt-6-mini-2027"` -> `o200k`,
   `"claude-sonnet-6"` -> `claude-modern`), falling back cleanly to `universal`
   for completely unknown names. Check the resolved family before routing.

Every text result is an estimate of **raw text** (use `chat_tokens` for chat
framing and `media::Profile` / `MediaEstimator` for multimodal attachments; see
[media.md](media.md)). The reference column below describes the counter used
during calibration for one representative per family. Even an exact local
representative can differ from another member or a hosted service. The Claude,
Gemini, and Grok profiles follow Tocolo's reconstructions or proxies.

| Family | Calibration representative | Local reference |
| --- | --- | --- |
| `universal` | 10-frontier median (`auto` / no-arg default) | derived |
""")
        for fam, model, quality in PROFILES:
            out.write(f"| `{fam}` | `{model}` | {quality} |\n")
        out.write("""
## Accepted names

The generator matches catalog backend or artifact digest, then adds reviewed
neighboring checkpoints, verified family-series extensions, and explicit
shortcuts. Its optional verification step compares the listed neighbors against
the family representative using development texts. No assertion of equivalence
is made for special tokens, framing or media.
""")
        for family in keys:
            out.write(f"\n### {family}\n\n")
            out.write(
                " · ".join(f"`{k}`" for k, v in sorted(mapping.items()) if v == family)
                + "\n"
            )
        docs = out.getvalue().encode("utf-8")
    for name, content in (("src/catalog.rs", rust), ("docs/models.md", docs)):
        path = ROOT / name
        if check:
            if path.read_bytes() != content:
                raise SystemExit(f"{name} differs from the generated catalog")
        else:
            path.write_bytes(content)
    print(len(included), "catalog IDs,", len(mapping), "spellings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="Compare with the pinned export without writing generated files")
    parser.add_argument("--assets")
    args = parser.parse_args()
    if args.verify:
        verify(args.assets)
    generate(check=args.check)
