"""Generate the human-readable model catalog from the runtime registry and mapping evidence."""

import json
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
models = json.loads((ROOT / "data/models.json").read_bytes())
mappings = json.loads((ROOT / "data/text_mappings.json").read_bytes())
cohort = set(json.loads((ROOT / "tests/fixtures/proxy_cohort.json").read_bytes()))
hosted = json.loads((ROOT / "docs/hosted-probe-results.json").read_bytes())["models"]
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
        f"The catalog contains {len(models)} case-sensitive IDs. The cohort column identifies the {len(cohort)} IDs "
        "that used the generic estimator in 1.1.0. An external tokenizer must be installed to use its counts. "
        "The diagnostic column shows exact local matches divided by usable hosted observations on the 50-string suite. "
        "A dash means this suite has no hosted score for that ID. Other benchmarks cover additional models. "
        "[Diagnostic measurements](diagnostic-validation.md) · [Validation by model](proxy-coverage.md) · [Artifact hashes, revisions and terms](../data/artifacts.json)"
    ),
    "",
]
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
            "| Identifier | Task | Text method | External tokenizer | In cohort | Diagnostic matches |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for m in group:
        name = m["id"]
        method = labels[m["backend"]]
        if name in mappings:
            if mappings[name]["basis"] == "configured_model":
                method = f"Configured from {mappings[name]['base_model']}"
            if mappings[name]["basis"] == "partial_fit":
                method = "Partially matched family tokenizer"
            if mappings[name]["basis"] == "emoji_fit":
                method = "Partial emoji reconstruction with o200k_base"
            method = f"[{method}]({mappings[name]['source']})"
        repo = m.get("artifact")
        measured = hosted[name]["measured"] if name in cohort else None
        diagnostic = f"{measured['matches']}/{measured['n']}" if measured else "—"
        lines.append(
            f"| `{name}` | {m['task']} | {method} | "
            + (f"`{repo}`" if repo else "—")
            + (" | Yes |" if name in cohort else " | — |")
            + f" {diagnostic} |"
        )
    lines.append("")
(ROOT / "docs/models.md").write_text("\n".join(lines))
