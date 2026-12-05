"""Generate the human-readable model catalog from the runtime registry and mapping evidence."""

import json
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
models = json.loads((ROOT / "data/models.json").read_bytes())
mappings = json.loads((ROOT / "data/text_mappings.json").read_bytes())
cohort = set(json.loads((ROOT / "tests/fixtures/proxy_cohort.json").read_bytes()))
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
        "[Validation by model](proxy-coverage.md) · [Artifact hashes, revisions and terms](../data/artifacts.json)"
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
            "| Identifier | Text method | External tokenizer | In cohort |",
            "| --- | --- | --- | --- |",
        ]
    )
    for m in group:
        name = m["id"]
        method = labels[m["backend"]]
        if name in mappings:
            method = f"[{method}]({mappings[name]['source']})"
        repo = m.get("artifact")
        lines.append(
            f"| `{name}` | {method} | "
            + (f"`{repo}`" if repo else "—")
            + (" | Yes |" if name in cohort else " | — |")
        )
    lines.append("")
(ROOT / "docs/models.md").write_text("\n".join(lines))
