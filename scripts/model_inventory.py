"""Generate the human-readable model catalog from the runtime registry and mapping evidence."""

import json
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    models = json.loads((ROOT / "data/models.json").read_bytes())
    mappings = json.loads((ROOT / "data/text_mappings.json").read_bytes())
    cohort = set(json.loads((ROOT / "tests/fixtures/proxy_cohort.json").read_bytes()))
    hosted = json.loads((ROOT / "docs/evidence/hosted-probe-results.json").read_bytes())["models"]
    inkling = json.loads((ROOT / "docs/evidence/inkling-parity.json").read_bytes())["families"]
    renderer = json.loads((ROOT / "docs/evidence/renderer-text-results.json").read_bytes())["models"]
    templates = json.loads((ROOT / "docs/evidence/prompt-template-results.json").read_bytes())[
        "models"
    ]
    featured = json.loads((ROOT / "docs/evidence/featured-text-results.json").read_bytes())["models"]
    muse = json.loads((ROOT / "docs/evidence/muse-spark-results.json").read_bytes())
    muse_wonder = json.loads((ROOT / "docs/evidence/dubias-route-results.json").read_bytes())[
        "independent"
    ]["muse_wonder_yfarmx"]
    mimo = json.loads((ROOT / "docs/evidence/mimo-results.json").read_bytes())["hosted_text"]
    inkling_diagnostics = {}
    for family in inkling.values():
        suite = family["suites"]["diagnostics"]
        for short in family["models"]:
            name = "thinkingmachines/" + short
            for prefix, field in (
                ("", "checkpoint_matches_hf"),
                ("tinker/", "tinker_matches_sdk"),
            ):
                inkling_diagnostics[prefix + name] = (
                    f"[{suite[field]}/{suite['inputs']}](studies/inkling.md)"
                )
    if hosted.keys() != cohort:
        raise ValueError("Diagnostic report must cover the original cohort")
    labels = {
        "o200k_base": "Bundled o200k_base",
        "cl100k_base": "Bundled cl100k_base",
        "artifact": "Published tokenizer",
        "reference": "Checkpoint or SDK reference",
        "inferred": "Inferred family tokenizer",
        "measured_o200k": "Measured o200k_base estimate",
        "claude": "Reconstructed Claude estimate",
        "proxy": "Generic estimate",
    }
    lines = [
        "# Model inventory",
        "",
        (
            f"The catalog contains {len(models)} canonical model IDs. Exact spelling takes precedence over case-insensitive lookup. See [how to resolve a model ID](application.md#resolve-a-model-id) for checkpoint names and gateway prefixes. The cohort column identifies the {len(cohort)} IDs "
            "that used the generic estimator in 1.1.0. An external tokenizer must be installed to use its counts. "
            "The two diagnostic columns show exact matches divided by comparisons on the same 50 strings. "
            "One compares with a provider SDK or checkpoint, the other with archived hosted usage. A dash means the corresponding evidence is unavailable in this suite. "
            "[Diagnostic measurements](studies/diagnostic-validation.md) · [Validation by model](studies/proxy-coverage.md) · [Artifact hashes, revisions and terms](../data/artifacts.json)"
        ),
        "",
        (
            "The [Korean checkpoint study](studies/korean-tokenizers.md) uses a separate 128-input corpus. "
            "See [coverage gaps](studies/model-gaps.md) for candidate models and evidence still needed."
        ),
        "",
    ]
    audio_labels = {
        "rate10": "10 tokens/s",
        "rate20": "20 tokens/s",
        "gemini_embedding": "25 tokens/s, up to 180 s",
        "rate25": "25 tokens/s",
        "rate32": "Gemini Developer API, 32 tokens/s",
        "qwen_tts_next": "200 tokens/s of original generated audio",
        "qwen7": "7 tokens/s, 1 s minimum",
        "qwen12_5": "12.5 tokens/s, 1 s minimum",
        "qwen_asr_flash": "Estimated audio positions, 12.5/s up to five minutes",
        "qwen3_asr": "Encoder positions",
        "voxtral_tts_reference": "24 kHz voice reference placeholders with boundary markers",
        "voxtral_tts_output": "Estimated semantic frames, 12.5/s",
        "voxtral_chunked": "375 positions per padded 30 s chunk",
        "voxtral_transcribe": "Estimated audio positions, 12.5/s",
        "nemotron_transcribe": "One input position per eight complete 10 ms mel frames, final group rounded up",
        "canary_salm": "Canary audio context positions with NeMo 2.5, minimum 320 samples at 16 kHz",
        "step_gen_frames": "Estimated temporal audio positions, 12.5/s",
        "parakeet_nemo_v2": "Valid encoder positions, checkpoint NeMo frontend",
        "parakeet_transformers_v3": "Valid encoder positions, checkpoint Transformers frontend",
        "cohere_transcribe": "Valid encoder positions per 16 kHz chunk up to 35 s",
        "gemma4_conformer": "Audio placeholder positions, truncated at 30 s",
        "gemma4_unified": "One audio placeholder per 640 samples at 16 kHz, rounded up, up to 30 s",
        "whisper_window": "1,500 encoder positions per submitted window of up to 30 s",
        "sov_transcribe": "375 positions per 30 s window, one window minimum",
        "higgs_codec_frames": "Estimated output codec frames, 25/s with eight codebooks",
        "phonon_latents": "Estimated generated latent frames, 12.5/s",
        "kanana_omni": "Estimated 16 kHz audio placeholders including delimiters",
        "nemotron_omni": "Estimated centered Parakeet placeholders at 16 kHz",
        "mimo_audio_patches": "SGLang audio patch positions at 24 kHz",
        "muse_voice_transcribe": "One acoustic token per 80 ms at 24 kHz, partial final chunk estimated",
        "muse_spark_open": "One audio position per 1,920 samples at 24 kHz, rounded up",
        "ming_latents": "continuous latent positions per 3,528 samples at 44.1 kHz",
        "breeze_codec": "16-codebook frames per 1,920 samples at 24 kHz",
        "fish_dac": "Semantic codec frames",
    }
    lines.extend(
        [
            "## Audio",
            "",
            "Rules apply to a single contiguous clip. [Units, sources and limits](studies/speech-and-frontier.md)",
            "",
            "| Identifier | Audio input | Audio output |",
            "| --- | --- | --- |",
        ]
    )
    for m in models:
        if m["id"] == "gpt-6.3-astra":
            lines.append("| `gpt-6.3-astra` | Estimated 10 context tokens/s, billed at twice the count | — |")
        elif audio := m.get("audio"):
            lines.append(
                f"| `{m['id']}` | {audio_labels.get(audio.get('input'), '—')} | {audio_labels.get(audio.get('output'), '—')} |"
            )
    lines.extend([
        "", "## Embeddings", "",
        "One row per model ID. The maximum input column shows a separate local budget when one is recorded. "
        "[Counting conventions and sources](multimodal.md) · [Korean embedding limits](studies/korean-tokenizers.md#embedding-limits)", "",
        "| Identifier | Context | Maximum input | Image | Video | Audio input | PDF |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ])
    for model in models:
        if model["task"] != "embedding":
            continue
        limits = model.get("limits", {})
        media = [model.get("vision"), model.get("video"), model.get("audio", {}).get("input"), model.get("pdf")]
        columns = " | ".join(f"`{rule}`" if rule else "—" for rule in media)
        lines.append(
            f"| `{model['id']}` | {limits.get('context_window', '—')} | "
            f"{limits.get('max_input_tokens', '—')} | {columns} |"
        )
    lines.extend(
        [
            "",
            "## Single-user prompts",
            "",
            "These IDs support one text-only user message. Kimi identifiers cover both checkpoint templates and measured hosting configurations. [Kimi input counts](studies/kimi-processors.md) Twenty-five Mistral identifiers count the mistral-common default request or measured provider frame. [Mistral processor measurements](studies/mistral-processors.md) Eighteen Claude identifiers use the bundled Messages reconstruction, ten Gemma 4 profiles and two LiquidAI LFM3/LFM2.5 profiles match their pinned Jinja templates, seven Amazon Ergo identifiers cover Amazon's checkpoint and Bedrock routes, and twenty-four Qwen IDs cover Qwen 3/3.5/3.8 checkpoints and hosted aliases. Gemini 4 Argon, Carbon and Hydrogen estimate the measured Vertex request. Seven GPT routes estimate OpenAI Responses usage and MiniMax M4 estimates plain chat usage. Six further profiles estimate specific OpenRouter provider configurations. GLM-5.4 supports the Z.ai Coding Plan Responses route. [Cross-route replay](studies/route-framing.md) DeepSeek V4.1 Flash and GLM‑5.3 Flash have exact checkpoint profiles and four hosted aliases. The checkpoint entries use their default template and generation prompt. [Measurements and scope](studies/user-messages.md)",
            "",
        ]
    )
    lines.extend(f"- `{m['id']}`" for m in models if m.get("single_user"))
    lines.extend(["", "## Text", ""])
    ordered = sorted(models, key=lambda m: (m["provider"].lower(), m["provider"], m["id"]))
    lines.extend(
        [
            "| Provider or repository namespace | Catalog IDs | Generic estimates |",
            "| --- | ---: | ---: |",
        ]
    )
    for provider, group in groupby(ordered, key=lambda m: m["provider"]):
        entries = list(group)
        generic = sum(m["backend"] == "proxy" for m in entries)
        lines.append(f"| [{provider}](#{provider.lower()}) | {len(entries)} | {generic} |")
    lines.append("")
    for provider, group in groupby(ordered, key=lambda m: m["provider"]):
        lines.extend(
            [
                f"## {provider}",
                "",
                "| Identifier | Task | Text method | External tokenizer | In cohort | SDK or checkpoint | Hosted |",
                "| --- | --- | --- | --- | --- | ---: | ---: |",
            ]
        )
        for m in group:
            name = m["id"]
            method = labels[m["backend"]]
            if name in mappings:
                if mappings[name]["basis"] == "configured_model":
                    method = f"Configured from {mappings[name]['base_model']}"
                if mappings[name]["basis"] == "documented_family":
                    method = "Estimate from documented model family"
                if mappings[name]["basis"] == "sdk_reference" and name == "qwen-max":
                    method = "DashScope SDK reference"
                if mappings[name]["basis"] == "partial_fit":
                    method = "Partially matched family tokenizer"
                if name == "amazon.nova-2-lite-v1:0":
                    method = "Measured Cohere Command A+ estimate"
                if (
                    m.get("artifact") == "xai-org/grok-2"
                    and mappings[name]["basis"] == "partial_fit"
                ):
                    method = "Partial ASCII word reconstruction using Grok 2 ranks"
                if mappings[name]["basis"] == "digit_fit":
                    method = "Partial ASCII digit reconstruction with o200k_base"
                if mappings[name]["basis"] == "grok_unicode_fit":
                    method = "Partial emoji and symbol reconstruction with o200k_base"
                method = f"[{method}]({mappings[name]['source']})"
            repo = m.get("artifact")
            measured = hosted[name]["measured"] if name in cohort else None
            diagnostic = f"{measured['matches']}/{measured['n']}" if measured else "—"
            local = hosted.get(name, {}).get("local_reference")
            reference = (
                f"{local['score']['matches']}/{local['score']['n']}" if local else "—"
            )
            reference = inkling_diagnostics.get(name, reference)
            if name in featured:
                matches = featured[name]["matches"]["diagnostics"]
                reference = f"[{matches}/50 checkpoint](evidence/featured-text-results.json)"
            if name in renderer:
                sdk = renderer[name]["suites"]["diagnostics"]
                reference = f"[{sdk['matches']}/{sdk['n']} SDK](evidence/renderer-text-results.json)"
            if name in mimo:
                measured = mimo[name]["native"]
                diagnostic = (
                    f"[{measured['matches']}/{measured['n']} hosted](evidence/mimo-results.json)"
                )
            if name == "meta/muse-wonder":
                hits = sum(
                    item["local"] == item["reported"] for item in muse_wonder.values()
                )
                diagnostic = f"[{hits}/{len(muse_wonder)} hosted](studies/route-framing.md)"
            if name == muse["model"]:
                measured = muse["estimate"]
                diagnostic = f"[{measured['matches']}/{measured['n']} hosted](evidence/muse-spark-results.json)"
            if name in templates:
                framed = templates[name]["rendered_marginal"]
                diagnostic += f" raw · [{framed['matches']}/{framed['n']} framed](studies/prompt-templates.md)"
            lines.append(
                f"| `{name}` | {m['task']} | {method} | "
                + (f"`{repo}`" if repo else "—")
                + (" | Yes |" if name in cohort else " | — |")
                + f" {reference} | {diagnostic} |"
            )
        lines.append("")
    (ROOT / "docs/models.md").write_text("\n".join(lines), encoding="utf-8")


    # Keep comparisons on the same inputs together, preserving which kind of
    # reference supplied the expected count for each suite.
    def results(stem):
        return json.loads((ROOT / "docs/evidence" / (stem + "-results.json")).read_bytes())


    def match_cell(score, baseline, cases):
        if score is None:
            return "—"
        return f"{score['matches']}/{cases} ({baseline['matches']})"


    application = results("common-prompt")
    edges = results("tokenizer-edge")
    diagnostics = results("hosted-probe")
    reports = (application, edges, diagnostics)
    if any(set(r["models"]) != cohort for r in reports):
        raise ValueError("Shared comparison reports differ from the frozen model cohort")
    rows = [
        "# Comparing the original 152 identifiers on the same prompts",
        "",
        "Every identifier received 31 application prompts, 56 edge cases and 50 diagnostic strings. Each cell gives exact matches over scored inputs, followed by the number matched by the original generic estimator in parentheses. A dash means that this source had no usable reference for the model. The two diagnostic columns use the same strings and different sources for the expected counts.",
        "",
        "Checkpoint and SDK agreement tests the selected local tokenizer. Hosted observations can include provider preprocessing. The application counts labeled hosted are recorded OpenAI input usage after the six-token request frame was removed. Some diagnostic observations also informed model selection. The raw reports include weighted errors and individual predictions. [Application prompts](../evidence/common-prompt-results.json) · [Edge cases](../evidence/tokenizer-edge-results.json) · [Diagnostics](../evidence/hosted-probe-results.json) · [Independent held-out checks](proxy-coverage.md)",
        "",
        "| Model ID | Application and edge reference | Application | Edge cases | Diagnostics, checkpoint / SDK | Diagnostics, hosted |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    source_labels = {
        None: "—",
        "checkpoint": "Checkpoint",
        "provider_local": "Provider SDK",
        "provider_recording": "Hosted (application only)",
    }
    for name in sorted(cohort):
        app, edge, diag = (r["models"][name] for r in reports)
        local = diag.get("local_reference")
        local_cell = "—"
        if local:
            baseline = diagnostics["local_references"][local["artifact"]]["baseline"]
            local_cell = match_cell(local["score"], baseline, local["score"]["n"])
        cells = [
            f"`{name}`",
            source_labels[app["evidence"]],
            match_cell(app["measured"], app["baseline"], len(application["prompts"])),
            match_cell(edge["measured"], edge["baseline"], len(edges["prompts"])),
            local_cell,
            match_cell(
                diag["measured"],
                diag["baseline"],
                diag["measured"]["n"] if diag["measured"] else 0,
            ),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    (ROOT / "docs/studies/cohort-accuracy.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
