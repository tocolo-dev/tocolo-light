"""Render the architecture diagram and archived Python timings for docs/."""

import html
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
THEMES = {
    "light": {
        "bg": "#ffffff",
        "grid": "#d7dee7",
        "panel": "#f6f8fa",
        "text": "#1f2328",
        "muted": "#535f6d",
        "teal": "#096955",
        "peer": "#667a92",
    },
    "dark": {
        "bg": "#0d1117",
        "grid": "#303b49",
        "panel": "#161b22",
        "text": "#e6edf3",
        "muted": "#a8b2bf",
        "teal": "#50d1ad",
        "peer": "#99adc6",
    },
}


class Diagram:
    def __init__(self, theme, height, title, description):
        self.ink = THEMES[theme]
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 {height}" width="860" height="{height}" role="img" aria-labelledby="title desc">',
            f'  <title id="title">{html.escape(title)}</title>',
            f'  <desc id="desc">{html.escape(description)}</desc>',
            f'  <rect x="0.5" y="0.5" width="859" height="{height - 1}" rx="10" fill="{self.ink["bg"]}" stroke="{self.ink["grid"]}"/>',
        ]
        self.label(22, 33, title, 18, weight=600)

    def label(self, x, y, text, size=13, color="text", weight=400, anchor="start"):
        self.lines.append(
            f'  <text x="{x:.1f}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" '
            f'font-weight="{weight}" font-size="{size}" fill="{self.ink[color]}">{html.escape(text)}</text>'
        )

    def rect(self, x, y, w, h, color, radius=2):
        self.lines.append(
            f'  <rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="{radius}" fill="{self.ink[color]}"/>'
        )

    def svg(self):
        return "\n".join([*self.lines, "</svg>", ""])


def build_architecture(theme):
    count = len(json.loads((ROOT / "data/models.json").read_bytes()))
    diagram = Diagram(
        theme,
        300,
        "How Tocolo counts a request",
        "Open a counter once, then reuse it. Local inputs pass through the Rust engine. "
        "Results include a count, its unit, quality and method.",
    )
    diagram.label(
        22,
        57,
        f"Open once with a model ID ({count} in the catalog) or your own tokenizer. Reuse the counter across requests.",
        14,
        "muted",
    )
    columns = [
        (
            "Inputs",
            "Text, batches and streams",
            "Chat history and tools",
            "Images, PDFs, audio and video",
            "Local files and directories",
        ),
        (
            "Local Rust engine",
            "Tokenize the full input",
            "or sample text windows",
            "Apply chat and media rules",
            "Keep each method’s quality",
        ),
        (
            "Results",
            "Count, unit, quality and method",
            "Byte spans and chunks",
            "Context checks and trimming",
            "Cost by usage category",
        ),
    ]
    for i, (heading, *lines) in enumerate(columns):
        x = 22 + 282 * i
        diagram.rect(x, 82, 252, 156, "panel", 8)
        diagram.label(x + 16, 112, heading, 16, "teal", 600)
        for j, line in enumerate(lines):
            diagram.label(x + 16, 140 + 24 * j, line, 14)
        if i < 2:
            diagram.label(x + 267, 166, "→", 18, "muted", anchor="middle")
    diagram.label(
        22,
        273,
        "Rust   ·   CLI   ·   Python   ·   Node.js / TS   ·   C   ·   C++   ·   Swift   ·   Go   ·   Ruby   ·   JVM   ·   .NET   ·   WebAssembly",
        13,
        "muted",
    )
    return diagram.svg()


def build_latency(theme_name: str) -> str:
    """Render archived data only. This command never runs the benchmark."""
    with (ROOT / "docs" / "evidence" / "python-count-latency.json").open() as stream:
        report = json.load(stream)
    rows = []
    for model, item in report["results"].items():
        medians = item["median_ns"]
        peer = min((m for m in medians if m != "tocolo"), key=medians.get)
        library = (
            "tiktoken"
            if peer in {"encode_ordinary", "encode_to_numpy"}
            else "HF Tokenizers"
        )
        rows.append((model, library, medians["tocolo"] / 1e6, medians[peer] / 1e6))

    height = 110 + 60 * len(rows)
    start, end = 326, 774
    maximum = max(max(a, b) for _, _, a, b in rows)
    step = max(1, math.ceil(maximum / 6))
    ticks = math.ceil(maximum / step)
    scale = (end - start) / (ticks * step)
    title = f"Python time to count {report['inputs']} texts"
    description = (
        "Median milliseconds per batch, single worker. Lower is faster. "
        + " ".join(
            f"{model}: Tocolo {a:.2f}, {lib} {b:.2f}." for model, lib, a, b in rows
        )
    )
    chart = Diagram(theme_name, height, title, description)
    chart.label(
        22,
        56,
        "Warm counters · one worker · median milliseconds per batch",
        14,
        "muted",
    )
    chart.label(834, 33, "Lower is faster", 14, "muted", anchor="end")
    for i in range(ticks + 1):
        x = start + i * step * scale
        chart.label(x, 86, f"{i * step} ms", 12, "muted", anchor="middle")
        chart.rect(round(x), 96, 1, height - 113, "grid", 0)
    for idx, (model, lib, ours, peer) in enumerate(rows):
        center = 121 + idx * 60
        chart.label(22, center + 4, model, 14, weight=600)
        for y, name, value, color in (
            (center - 10, "Tocolo", ours, "teal"),
            (center + 10, lib, peer, "peer"),
        ):
            chart.label(start - 14, y + 4, name, 13, "muted", anchor="end")
            extent = value * scale
            chart.rect(start, y - 6, extent, 12, color)
            chart.label(start + extent + 8, y + 4, f"{value:.2f}", 13)
    return chart.svg()


def comparison_table():
    data = json.loads((ROOT / "docs/evidence/python-count-latency.json").read_bytes())
    versions = data["versions"]
    lines = [
        (
            f"{data['machine']['processor']} · CPython {data['machine']['python']} · "
            f"Tocolo {versions.get('tocolo') or versions['tocolo-native']} · tiktoken {versions['tiktoken']} · "
            f"Tokenizers {versions['tokenizers']} · {data['rounds']} rounds"
        ),
        "",
        "| Model | Tocolo (ms) | Reference call | Reference (ms) |",
        "| --- | ---: | --- | ---: |",
    ]
    for model, item in data["results"].items():
        ns = item["median_ns"]
        best = min((m for m in ns if m != "tocolo"), key=ns.get)
        lines.append(
            f"| `{model}` | {ns['tocolo'] / 1e6:.2f} | `{best}` | {ns[best] / 1e6:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    guide = ROOT / "docs/benchmarks.md"
    start, end = "<!-- python-count:start -->", "<!-- python-count:end -->"
    prefix, body = guide.read_text(encoding="utf-8").split(start)
    _, suffix = body.split(end)
    guide.write_text(
        f"{prefix}{start}\n{comparison_table()}\n{end}{suffix}", encoding="utf-8"
    )
    ASSETS.mkdir(parents=True, exist_ok=True)
    for stem, fn in (
        ("architecture", build_architecture),
        ("python-count", build_latency),
    ):
        for theme in THEMES:
            svg = fn(theme)
            ET.fromstring(svg)
            path = ASSETS / f"{stem}-{theme}.svg"
            path.write_text(svg, encoding="utf-8")
            print(f"Wrote {path.relative_to(ROOT)} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
