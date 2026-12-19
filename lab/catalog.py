"""Build a finite allowlist from the pinned catalog. Never infer arbitrary suffixes."""

import argparse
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


def generate():
    models = {m["id"]: m for m in json.loads((REF / "data/models.json").read_bytes())}
    pins = json.loads((REF / "data/artifacts.json").read_bytes())

    def digest(name):
        return pins[models[name]["artifact"]]["sha256"]

    hashes = {
        digest(model): family
        for family, model, _ in PROFILES
        if models[model].get("artifact")
    }
    for family, ids in NEIGHBOURS.items():
        for model in ids:
            assert hashes.setdefault(digest(model), family) == family
    mapping = {}
    keys = [p[0] for p in PROFILES]

    def register(name, family):
        assert name.isascii() and family in keys
        assert mapping.setdefault(name.lower(), family) == family

    for family in keys:
        register(family, family)
        for name in SHORTCUTS.get(family, []):
            register(name, family)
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

    with open(ROOT / "src/catalog.rs", "w") as out:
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
    with open(ROOT / "docs/models.md", "w") as out:
        out.write(f"""# Model routing

These {len(keys)} profiles cover {len(included)} IDs in Tocolo's pinned model catalog at
`{BASE}`. The lookup table contains {len(mapping)} spellings including family names,
shortcuts and selected provider prefixes. Matching ignores ASCII case. It requires
the entire name. No network lookup, date guessing or prefix fallback occurs.

Every result is an estimate of **raw text**. The reference column describes
the counter used during calibration for one representative per family. Even an
exact local representative can differ from another member or a hosted service.
The Claude, Gemini and Grok profiles follow Tocolo's reconstructions or proxies.
Use a specific ID when possible. The shortcut `claude` selects `claude-modern`.

| Family | Calibration representative | Local reference |
| --- | --- | --- |
""")
        for fam, model, quality in PROFILES:
            out.write(f"| `{fam}` | `{model}` | {quality} |\n")
        out.write("""
## Accepted names

The generator matches catalog backend or artifact digest, then adds reviewed
neighboring checkpoints and explicit shortcuts. Its optional verification step
compares the listed neighbors against the family representative using development
texts. No assertion of equivalence is made for special tokens, framing or media.
""")
        for family in keys:
            out.write(f"\n### {family}\n\n")
            out.write(
                " · ".join(f"`{k}`" for k, v in sorted(mapping.items()) if v == family)
                + "\n"
            )
    print(len(included), "catalog IDs,", len(mapping), "spellings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--assets")
    args = parser.parse_args()
    if args.verify:
        verify(args.assets)
    generate()
