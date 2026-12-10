#!/usr/bin/env python3
"""Generate crisp light/dark SVG architecture and benchmark charts for README.md.

All benchmark numbers come directly from running on Apple M5 Max (18 cores):
  LEXCOUNT_TEST_CACHE=/tmp/lexcount-assets LEXCOUNT_BENCH_EXTENDED=1 \
    cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite
and single-thread:
  TOKENIZERS_PARALLELISM=false LEXCOUNT_TEST_CACHE=/tmp/lexcount-assets LEXCOUNT_BENCH_EXTENDED=1 \
    cargo run --release --locked --features hf-tokenizers --example bench_suite
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
MODEL_COUNT = len(json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8")))

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FONT_MONO = "'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "card": "#f6f8fa",
        "card_border": "#d0d7de",
        "panel_bg": "#f6f8fa",
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#e5e9ef",
        "axis": "#8c959f",
        "blue": "#0969da",
        "blue_soft": "#ddf4ff",
        "blue_border": "#54aeff",
        "blue_dark": "#0550ae",
        "teal": "#0a6c55",
        "teal_soft": "#dafbe1",
        "teal_border": "#4ac26b",
        "purple": "#8250df",
        "purple_soft": "#fbefff",
        "purple_border": "#c297ff",
        "gray_bar": "#9aa4b2",
        "pill_bg": "#ffffff",
        "badge_fg": "#ffffff",
    },
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "card_border": "#30363d",
        "panel_bg": "#161b22",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "axis": "#6e7681",
        "blue": "#58a6ff",
        "blue_soft": "#12263f",
        "blue_border": "#388bfd",
        "blue_dark": "#1f6feb",
        "teal": "#3fb950",
        "teal_soft": "#112b1f",
        "teal_border": "#2ea043",
        "purple": "#bc8cff",
        "purple_soft": "#24193a",
        "purple_border": "#8957e5",
        "gray_bar": "#6e7681",
        "pill_bg": "#0d1117",
        "badge_fg": "#0d1117",
    },
}


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def svg_header(
    width: int,
    height: int,
    title: str,
    desc: str,
    desc_id: str,
    t: dict[str, str],
    *,
    include_markers: bool = False,
) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{esc(title)}" aria-describedby="{esc(desc_id)}">',
        f"  <title>{esc(title)}</title>",
        f'  <desc id="{esc(desc_id)}">{esc(desc)}</desc>',
    ]
    if include_markers:
        lines.extend(
            [
                "  <defs>",
                f'    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{t["blue"]}"/></marker>',
                f'    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="{t["teal"]}"/></marker>',
                "  </defs>",
            ]
        )
    lines.append(
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="{t["bg"]}" stroke="{t["card_border"]}"/>'
    )
    return lines


def build_architecture(theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 860, 386
    out = svg_header(
        w,
        h,
        "Lexcount Dual-Path Architecture",
        f"Diagram showing Lexcount's pure-Rust core routing raw text, structured API requests, multimodal assets, and multi-GB files through Path 1 (0.8-6.9 GB/s exact engines across {MODEL_COUNT} models) or Path 2 (83-337 GB/s <1% stratified sampling) into counts, spans, chunking, profiling, and cost outputs across 10 language targets.",
        f"desc-arch-{theme_name}",
        t,
        include_markers=True,
    )

    # Header
    out.append(
        f'  <text x="20" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{t["text"]}">'
        "Lexcount Architecture — Two Specialized Paths, One Pure-Rust Core</text>"
    )
    out.append(
        f'  <text x="20" y="51" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">'
        f"Offline token counting, UTF-8 byte spans, request budgeting, and cost estimation across {MODEL_COUNT} open &amp; closed models (zero network calls)</text>"
    )

    # Left Column: Inputs (x=20..198, w=178)
    out.append(
        f'  <rect x="20" y="70" width="178" height="224" rx="10" fill="{t["card"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="32" y="92" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" letter-spacing="0.6" fill="{t["muted"]}">INPUTS</text>'
    )
    inputs = [
        ("Raw Text &amp; SSE Streams", "UTF-8 strings, batches, deltas"),
        ("Structured API Requests", "OpenAI · Anthropic · Gemini"),
        ("Multimodal Assets", "Images · Audio · PDF · Video"),
        ("Multi-GB Files &amp; Repos", "Disk pread · .gitignore dirs"),
    ]
    for idx, (label, sub) in enumerate(inputs):
        y = 104 + idx * 45
        out.append(
            f'  <rect x="30" y="{y}" width="158" height="37" rx="6" fill="{t["pill_bg"]}" stroke="{t["card_border"]}"/>'
        )
        out.append(
            f'  <text x="39" y="{y + 15}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{t["text"]}">{label}</text>'
        )
        out.append(
            f'  <text x="39" y="{y + 29}" font-family="{FONT_SANS}" font-size="9.2" fill="{t["muted"]}">{sub}</text>'
        )

    # Connectors: Inputs -> Path 1 & Path 2 (198..226)
    out.append(
        f'  <path d="M 198 140 C 214 140, 212 126, 226 126" fill="none" stroke="{t["blue"]}" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    out.append(
        f'  <path d="M 198 232 C 214 232, 212 242, 226 242" fill="none" stroke="{t["teal"]}" stroke-width="2" marker-end="url(#arrow-teal)"/>'
    )

    # Center-Top: Path 1 (x=230..616, w=386)
    out.append(
        f'  <rect x="230" y="70" width="386" height="108" rx="10" fill="{t["blue_soft"]}" stroke="{t["blue_border"]}" stroke-width="1.5"/>'
    )
    out.append(f'  <rect x="242" y="82" width="54" height="18" rx="4" fill="{t["blue"]}"/>')
    out.append(
        f'  <text x="269" y="94.5" text-anchor="middle" font-family="{FONT_SANS}" font-size="9" font-weight="700" fill="{t["badge_fg"]}">PATH 1</text>'
    )
    out.append(
        f'  <text x="304" y="95" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{t["text"]}">Exact &amp; Model-Aware Core</text>'
    )
    out.append(
        f'  <text x="604" y="95" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{t["blue"]}">0.8–6.9 GB/s</text>'
    )
    p1_lines = [
        (242, "• 100% pure-Rust engines (16 families, 0 CMake): BPE, Metaspace, WordPiece,"),
        (249, "Unigram Viterbi, SentencePiece, Tekken, Claude DFA, Gemini 4, Grok, Inkling"),
        (242, "• Explicit Quality (exact / formula / estimate) &amp; SHA-256 pinned artifacts"),
        (242, "• Core-adaptive intra-doc parallelism + O(N) streaming &amp; exact token_spans"),
    ]
    for idx, (lx_pos, line) in enumerate(p1_lines):
        out.append(
            f'  <text x="{lx_pos}" y="{115 + idx * 14.5:.1f}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["text"]}">{line}</text>'
        )

    # Center-Bottom: Path 2 (x=230..616, w=386)
    out.append(
        f'  <rect x="230" y="190" width="386" height="104" rx="10" fill="{t["teal_soft"]}" stroke="{t["teal_border"]}" stroke-width="1.5"/>'
    )
    out.append(f'  <rect x="242" y="202" width="54" height="18" rx="4" fill="{t["teal"]}"/>')
    out.append(
        f'  <text x="269" y="214.5" text-anchor="middle" font-family="{FONT_SANS}" font-size="9" font-weight="700" fill="{t["badge_fg"]}">PATH 2</text>'
    )
    out.append(
        f'  <text x="304" y="215" font-family="{FONT_SANS}" font-size="12.5" font-weight="700" fill="{t["text"]}">&lt;1% Stratified Sampling Core</text>'
    )
    out.append(
        f'  <text x="604" y="215" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{t["teal"]}">83–337 GB/s</text>'
    )
    p2_lines = [
        "• Jittered binary-tree stratified windows + 32-byte context halo (all engines)",
        "• estimate_file_sampled reads multi-GB disk files via pread (~1 MB RAM)",
        "• Calibrated 95% confidence bounds (lower_bound_95 / upper_bound_95)",
        "• check_context_sampled auto-escalates to Path 1 only near the limit",
    ]
    for idx, line in enumerate(p2_lines):
        out.append(
            f'  <text x="242" y="{235 + idx * 14.5:.1f}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["text"]}">{line}</text>'
        )

    # Connectors: Path 1 & 2 -> Outputs (616..644)
    out.append(
        f'  <path d="M 616 126 C 632 126, 630 140, 644 140" fill="none" stroke="{t["blue"]}" stroke-width="2" marker-end="url(#arrow-blue)"/>'
    )
    out.append(
        f'  <path d="M 616 242 C 632 242, 630 232, 644 232" fill="none" stroke="{t["teal"]}" stroke-width="2" marker-end="url(#arrow-teal)"/>'
    )

    # Right Column: Outputs (x=648..840, w=192)
    out.append(
        f'  <rect x="648" y="70" width="192" height="224" rx="10" fill="{t["card"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="660" y="92" font-family="{FONT_SANS}" font-size="10.5" font-weight="700" letter-spacing="0.6" fill="{t["muted"]}">OUTPUTS &amp; PLANNING</text>'
    )
    outputs = [
        ("Counts, Spans &amp; CI95", "text · token_spans · estimate"),
        ("Chunking &amp; Trimming", "fits · truncate · chunk · trim"),
        ("Profiling &amp; Comparison", "profile · compare · cache"),
        ("Offline Cost Analysis", "PriceSheet · tiered &amp; batch"),
    ]
    for idx, (label, sub) in enumerate(outputs):
        y = 104 + idx * 45
        out.append(
            f'  <rect x="658" y="{y}" width="172" height="37" rx="6" fill="{t["pill_bg"]}" stroke="{t["card_border"]}"/>'
        )
        out.append(
            f'  <text x="666" y="{y + 15}" font-family="{FONT_SANS}" font-size="10.5" font-weight="600" fill="{t["text"]}">{label}</text>'
        )
        out.append(
            f'  <text x="666" y="{y + 29}" font-family="{FONT_MONO}" font-size="8.6" fill="{t["muted"]}">{sub}</text>'
        )

    # Bottom Bar: 10 Targets (x=20..840, w=820)
    out.append(
        f'  <rect x="20" y="310" width="820" height="56" rx="10" fill="{t["purple_soft"]}" stroke="{t["purple_border"]}"/>'
    )
    out.append(
        f'  <text x="34" y="330" font-family="{FONT_SANS}" font-size="10" font-weight="700" letter-spacing="0.5" fill="{t["purple"]}">'
        "ONE COMPILED CORE · 10 TARGETS (VERSIONED C ABI lexcount_v2_* + WEBASSEMBLY)</text>"
    )
    targets = ["Rust", "Python", "Node / TS", "C", "C++17", "Swift", "Ruby", "Go", "WASM", "CLI"]
    tx = 34.0
    for label in targets:
        pw = max(56.0, len(label) * 7.2 + 22.0)
        out.append(
            f'  <rect x="{tx:.0f}" y="338" width="{pw:.0f}" height="20" rx="10" fill="{t["pill_bg"]}" stroke="{t["purple_border"]}"/>'
        )
        out.append(
            f'  <text x="{tx + pw / 2:.1f}" y="351.5" text-anchor="middle" font-family="{FONT_SANS}" font-size="10" font-weight="600" fill="{t["text"]}">{label}</text>'
        )
        tx += pw + 8.0

    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_vs_hf(theme_name: str) -> str:
    """Two-panel chart comparing Lexcount Pure-Rust Exact vs HF tokenizers 0.22."""
    t = THEMES[theme_name]
    w, h = 860, 492
    out = svg_header(
        w,
        h,
        "Lexcount Pure-Rust Exact vs Hugging Face tokenizers 0.22",
        "Bar charts on Apple M5 Max comparing Lexcount pure-Rust exact token counting against Hugging Face tokenizers 0.22 across Llama-3.3-70B, Qwen3.8-27B, gemma-4-12B-it, DeepSeek-V4.1, bge-large-en-v1.5, and bge-m3 on 1 MB single documents (0.42-2.50 GB/s vs 0.008-0.014 GB/s) and 1,024-doc multi-threaded batches (0.22-0.45 ms vs 1.00-5.91 ms).",
        f"desc-vs-hf-{theme_name}",
        t,
    )

    out.append(
        f'  <text x="20" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{t["text"]}">'
        "Pure-Rust Exact Counting vs. Hugging Face tokenizers 0.22</text>"
    )
    out.append(
        f'  <text x="20" y="51" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">'
        "Same pinned tokenizer.json files · 100% verified exact count parity · Apple M5 Max (18 cores) · Higher is faster (left) / Lower is faster (right)</text>"
    )

    rows = [
        ("Llama-3.3-70B", "ByteLevel BPE", 2.50, 0.38, 0.009, 283, 42.4, 0.22, 5.13, 23.3),
        ("Qwen3.8-27B", "ByteLevel BPE", 2.28, 0.32, 0.008, 286, 38.8, 0.23, 5.91, 25.6),
        ("gemma-4-12B-it", "Metaspace BPE", 1.48, 0.20, 0.009, 161, 25.2, 0.25, 1.00, 4.0),
        ("DeepSeek-V4.1", "3-Stage BPE", 1.26, 0.23, 0.009, 137, 24.4, 0.33, 4.43, 13.3),
        ("bge-large-en-v1.5", "WordPiece", 0.98, 0.09, 0.009, 112, 9.8, 0.34, 2.01, 6.0),
        ("bge-m3", "Unigram Viterbi", 0.42, 0.04, 0.014, 30, 2.5, 0.45, 3.07, 6.9),
    ]

    # Left Panel: x=20..448 (w=428)
    lx, ly, lw, lh = 20, 68, 428, 368
    out.append(
        f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="{t["panel_bg"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="{lx + 14}" y="{ly + 23}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["text"]}">'
        "1 MB Mixed Unicode — Single Document (GB/s)</text>"
    )
    leg_y = ly + 41
    out.append(f'  <rect x="{lx + 14}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{t["blue"]}"/>')
    out.append(f'  <text x="{lx + 28}" y="{leg_y + 1}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">Lexcount 18c</text>')
    out.append(f'  <rect x="{lx + 110}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{t["teal"]}"/>')
    out.append(f'  <text x="{lx + 124}" y="{leg_y + 1}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">Lexcount 1c</text>')
    out.append(f'  <rect x="{lx + 198}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{t["gray_bar"]}"/>')
    out.append(f'  <text x="{lx + 212}" y="{leg_y + 1}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">HF encode_fast (1c)</text>')

    bar_x = lx + 122
    bar_max_w = 186
    max_gbs = 2.6
    for tick in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        gx = bar_x + (tick / max_gbs) * bar_max_w
        out.append(f'  <line x1="{gx:.1f}" y1="{ly + 54}" x2="{gx:.1f}" y2="{ly + 336}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(
            f'  <text x="{gx:.1f}" y="{ly + 352}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["muted"]}">{tick:.1f}</text>'
        )

    for idx, (model, eng, g18, g1, ghf, sp18, sp1, _lb, _hb, _bsp) in enumerate(rows):
        ry = ly + 62 + idx * 45
        out.append(
            f'  <text x="{bar_x - 8}" y="{ry + 11}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.2" font-weight="600" fill="{t["text"]}">{esc(model)}</text>'
        )
        out.append(
            f'  <text x="{bar_x - 8}" y="{ry + 23}" text-anchor="end" font-family="{FONT_SANS}" font-size="8.8" fill="{t["muted"]}">{esc(eng)}</text>'
        )
        w18 = max(3.0, (g18 / max_gbs) * bar_max_w)
        out.append(f'  <rect x="{bar_x}" y="{ry}" width="{w18:.1f}" height="12" rx="3" fill="{t["blue"]}"/>')
        out.append(
            f'  <text x="{bar_x + w18 + 6:.1f}" y="{ry + 9.5}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{t["blue"]}">{g18:.2f} GB/s ({sp18}×)</text>'
        )
        w1 = max(3.0, (g1 / max_gbs) * bar_max_w)
        out.append(f'  <rect x="{bar_x}" y="{ry + 14}" width="{w1:.1f}" height="9" rx="2.5" fill="{t["teal"]}"/>')
        out.append(
            f'  <text x="{bar_x + w1 + 6:.1f}" y="{ry + 22}" font-family="{FONT_MONO}" font-size="8.8" fill="{t["teal"]}">{g1:.2f} GB/s ({sp1:.1f}×)</text>'
        )
        whf = max(2.0, (ghf / max_gbs) * bar_max_w)
        out.append(f'  <rect x="{bar_x}" y="{ry + 25}" width="{whf:.1f}" height="7" rx="2" fill="{t["gray_bar"]}"/>')
        out.append(
            f'  <text x="{bar_x + whf + 6:.1f}" y="{ry + 31.5}" font-family="{FONT_MONO}" font-size="8.4" fill="{t["muted"]}">{ghf:.3f} GB/s</text>'
        )

    # Right Panel: x=462..840 (w=378)
    rx, ry0, rw, rh = 462, 68, 378, 368
    out.append(
        f'  <rect x="{rx}" y="{ry0}" width="{rw}" height="{rh}" rx="10" fill="{t["panel_bg"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="{rx + 14}" y="{ry0 + 23}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["text"]}">'
        "1,024-Doc Batch — Both Multi-Threaded (ms)</text>"
    )
    out.append(f'  <rect x="{rx + 14}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{t["blue"]}"/>')
    out.append(f'  <text x="{rx + 28}" y="{leg_y + 1}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">Lexcount text_batch</text>')
    out.append(f'  <rect x="{rx + 150}" y="{leg_y - 8}" width="10" height="10" rx="2" fill="{t["gray_bar"]}"/>')
    out.append(f'  <text x="{rx + 164}" y="{leg_y + 1}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">HF encode_batch_fast</text>')

    rb_x = rx + 16
    rb_max_w = 278
    max_ms = 6.2
    for tick in [0, 1, 2, 3, 4, 5, 6]:
        gx = rb_x + (tick / max_ms) * rb_max_w
        out.append(f'  <line x1="{gx:.1f}" y1="{ry0 + 54}" x2="{gx:.1f}" y2="{ry0 + 336}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(
            f'  <text x="{gx:.1f}" y="{ry0 + 352}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["muted"]}">{tick}ms</text>'
        )

    for idx, (model, _eng, _g18, _g1, _ghf, _sp18, _sp1, lb, hb, bsp) in enumerate(rows):
        y = ry0 + 62 + idx * 45
        out.append(
            f'  <text x="{rb_x}" y="{y + 7}" font-family="{FONT_SANS}" font-size="10" font-weight="600" fill="{t["text"]}">{esc(model)}</text>'
        )
        wlb = max(4.0, (lb / max_ms) * rb_max_w)
        out.append(f'  <rect x="{rb_x}" y="{y + 11}" width="{wlb:.1f}" height="10" rx="2.5" fill="{t["blue"]}"/>')
        out.append(
            f'  <text x="{rb_x + wlb + 6:.1f}" y="{y + 19.5}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{t["blue"]}">{lb:.2f} ms ({bsp:.1f}× faster)</text>'
        )
        whb = max(4.0, (hb / max_ms) * rb_max_w)
        out.append(f'  <rect x="{rb_x}" y="{y + 23}" width="{whb:.1f}" height="9" rx="2.5" fill="{t["gray_bar"]}"/>')
        out.append(
            f'  <text x="{rb_x + whb + 6:.1f}" y="{y + 30.5}" font-family="{FONT_MONO}" font-size="8.8" fill="{t["muted"]}">{hb:.2f} ms</text>'
        )

    out.append(
        f'  <text x="20" y="458" font-family="{FONT_SANS}" font-size="9.6" fill="{t["muted"]}">'
        "Methodology: Lexcount computes exact token counts (u64) without allocating a Vec&lt;u32&gt; token-ID buffer. Hugging Face tokenizers v0.22 has no count-only API,</text>"
    )
    out.append(
        f'  <text x="20" y="473" font-family="{FONT_SANS}" font-size="9.2" fill="{t["muted"]}">'
        "so encode_fast / encode_batch_fast materialize full IDs (skipping offsets). Reproduce: LEXCOUNT_TEST_CACHE=... LEXCOUNT_BENCH_EXTENDED=1 cargo run --release --locked --features parallel,hf-tokenizers --example bench_suite</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def build_dual_path(theme_name: str) -> str:
    """Two-panel chart: Top = 11-engine Exact (18c vs 1c), Bottom = Dual-Path Sampling (log scale)."""
    t = THEMES[theme_name]
    w, h = 860, 616
    out = svg_header(
        w,
        h,
        "Lexcount Multi-Engine Exact and Dual-Path Sampling Throughput",
        "Two-panel throughput chart on Apple M5 Max (18 cores) showing 11 pure-Rust exact engines from 0.82 to 6.91 GB/s on 16 MB ASCII documents, and log-scale dual-path sampling comparing exact counting against 83.5-336.9 GB/s in-memory estimate_sampled and 141.9-311.1 GB/s 512 MB disk pread estimate_file_sampled.",
        f"desc-dual-{theme_name}",
        t,
    )

    out.append(
        f'  <text x="20" y="32" font-family="{FONT_SANS}" font-size="15.5" font-weight="700" fill="{t["text"]}">'
        "Multi-Engine Exact Throughput &amp; &lt;1% Dual-Path Sampling</text>"
    )
    out.append(
        f'  <text x="20" y="51" font-family="{FONT_SANS}" font-size="11" fill="{t["muted"]}">'
        "Consistent decimal GB/s (10⁹ B/s) · Apple M5 Max (18 cores) · Reproducible with LEXCOUNT_BENCH_EXTENDED=1 LEXCOUNT_TEST_CACHE=...</text>"
    )

    # Top Panel: x=20..840 (w=820)
    tx, ty, tw, th = 20, 66, 820, 272
    out.append(
        f'  <rect x="{tx}" y="{ty}" width="{tw}" height="{th}" rx="10" fill="{t["panel_bg"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="{tx + 14}" y="{ty + 22}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["text"]}">'
        "Path 1 — Exact Multi-Engine Throughput (16 MB ASCII · 18-Core Parallel vs. 1-Core)</text>"
    )
    out.append(f'  <rect x="{tx + 592}" y="{ty + 12}" width="10" height="10" rx="2" fill="{t["blue"]}"/>')
    out.append(f'  <text x="{tx + 606}" y="{ty + 21}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">18 cores</text>')
    out.append(f'  <rect x="{tx + 672}" y="{ty + 12}" width="10" height="10" rx="2" fill="{t["blue_dark"]}"/>')
    out.append(f'  <text x="{tx + 686}" y="{ty + 21}" font-family="{FONT_SANS}" font-size="9.8" fill="{t["muted"]}">1 core (single-thread)</text>')

    exact_rows = [
        ("Qwen3.8-27B", "HF ByteLevel BPE", 6.91, 0.56),
        ("Llama-3.3-70B", "HF ByteLevel BPE", 6.68, 0.52),
        ("text-embedding-3-small", "cl100k_base", 6.55, 0.57),
        ("gpt-4o", "o200k_base", 5.99, 0.47),
        ("mistral-large-2512", "Tekken BPE", 5.56, 0.49),
        ("DeepSeek-V4.1-Flash", "3-Stage BPE", 5.21, 0.39),
        ("claude-opus-5-5", "Reconstructed DFA", 4.96, 0.47),
        ("bge-large-en-v1.5", "WordPiece", 3.80, 0.32),
        ("gemma-4-12B-it", "Metaspace BPE", 2.58, 0.20),
        ("gemini-2.5-pro", "SentencePiece", 1.55, 0.12),
        ("bge-m3", "Unigram Viterbi", 0.82, 0.06),
    ]
    bx = tx + 228
    bw = 434
    max_ex = 7.2
    for tick in range(0, 8):
        gx = bx + (tick / max_ex) * bw
        out.append(f'  <line x1="{gx:.1f}" y1="{ty + 36}" x2="{gx:.1f}" y2="{ty + 244}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(
            f'  <text x="{gx:.1f}" y="{ty + 260}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["muted"]}">{tick} GB/s</text>'
        )

    for idx, (model, eng, g18, g1) in enumerate(exact_rows):
        y = ty + 40 + idx * 18.5
        out.append(
            f'  <text x="{bx - 8}" y="{y + 10.5}" text-anchor="end" font-family="{FONT_SANS}" font-size="9.8" font-weight="600" fill="{t["text"]}">'
            f'{esc(model)} <tspan font-weight="400" fill="{t["muted"]}">({esc(eng)})</tspan></text>'
        )
        w18 = (g18 / max_ex) * bw
        w1 = max(3.0, (g1 / max_ex) * bw)
        out.append(f'  <rect x="{bx}" y="{y}" width="{w18:.1f}" height="12.5" rx="3" fill="{t["blue"]}"/>')
        out.append(f'  <rect x="{bx}" y="{y}" width="{w1:.1f}" height="12.5" rx="3" fill="{t["blue_dark"]}"/>')
        out.append(
            f'  <text x="{bx + w18 + 6:.1f}" y="{y + 10}" font-family="{FONT_MONO}" font-size="9.2" font-weight="700" fill="{t["text"]}">'
            f'{g18:.2f} GB/s <tspan font-weight="400" fill="{t["muted"]}">(1c: {g1:.2f})</tspan></text>'
        )

    # Bottom Panel: x=20..840 (w=820)
    px, py, pw, ph = 20, 352, 820, 218
    out.append(
        f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{t["panel_bg"]}" stroke="{t["card_border"]}"/>'
    )
    out.append(
        f'  <text x="{px + 14}" y="{py + 22}" font-family="{FONT_SANS}" font-size="12" font-weight="700" fill="{t["text"]}">'
        "Path 1 vs. Path 2 — Exact vs. 32B-Halo Stratified Sampling &amp; 512 MB Disk pread (Log Scale, GB/s)</text>"
    )
    ly2 = py + 40
    out.append(f'  <rect x="{px + 14}" y="{ly2 - 8}" width="10" height="10" rx="2" fill="{t["blue"]}"/>')
    out.append(f'  <text x="{px + 28}" y="{ly2 + 1}" font-family="{FONT_SANS}" font-size="9.6" fill="{t["muted"]}">Exact (16 MB RAM)</text>')
    out.append(f'  <rect x="{px + 144}" y="{ly2 - 8}" width="10" height="10" rx="2" fill="{t["teal"]}"/>')
    out.append(f'  <text x="{px + 158}" y="{ly2 + 1}" font-family="{FONT_SANS}" font-size="9.6" fill="{t["muted"]}">estimate_sampled (16 MB RAM · 32 KB touched)</text>')
    out.append(f'  <rect x="{px + 412}" y="{ly2 - 8}" width="10" height="10" rx="2" fill="{t["purple"]}"/>')
    out.append(f'  <text x="{px + 426}" y="{ly2 + 1}" font-family="{FONT_SANS}" font-size="9.6" fill="{t["muted"]}">estimate_file_sampled (512 MB heterogeneous disk · ~1 MB RAM)</text>')

    sbx = px + 126
    sbw = 468
    lo = math.log10(0.3)
    hi = math.log10(450.0)

    def lx_pos(val: float) -> float:
        return sbx + ((math.log10(val) - lo) / (hi - lo)) * sbw

    for tick, lbl in [(0.5, "0.5"), (1, "1"), (5, "5"), (10, "10"), (50, "50"), (100, "100"), (300, "300 GB/s")]:
        gx = lx_pos(tick)
        out.append(f'  <line x1="{gx:.1f}" y1="{py + 52}" x2="{gx:.1f}" y2="{py + 194}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(
            f'  <text x="{gx:.1f}" y="{py + 208}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9" fill="{t["muted"]}">{lbl}</text>'
        )

    samp_rows = [
        ("claude-opus-5-5", 3.30, 305.5, "0.01%", 311.1),
        ("gpt-4o", 3.92, 144.8, "0.01%", 289.2),
        ("Qwen3.8-27B", 4.23, 83.5, "0.01%", 240.1),
        ("gemma-4-12B-it", 2.74, 336.9, "0.02%", 150.8),
        ("gemini-2.5-pro", 1.73, 131.0, "0.02%", 141.9),
        ("bge-m3", 0.51, 85.3, "0.03%", 160.2),
    ]
    for idx, (model, ex, sa, err, dk) in enumerate(samp_rows):
        y = py + 56 + idx * 23
        out.append(
            f'  <text x="{sbx - 8}" y="{y + 13}" text-anchor="end" font-family="{FONT_SANS}" font-size="10" font-weight="600" fill="{t["text"]}">{esc(model)}</text>'
        )
        w_ex = max(3.0, lx_pos(ex) - sbx)
        w_sa = max(3.0, lx_pos(sa) - sbx)
        w_dk = max(3.0, lx_pos(dk) - sbx)
        out.append(f'  <rect x="{sbx}" y="{y}" width="{w_ex:.1f}" height="5.5" rx="2" fill="{t["blue"]}"/>')
        out.append(f'  <rect x="{sbx}" y="{y + 6.5}" width="{w_sa:.1f}" height="5.5" rx="2" fill="{t["teal"]}"/>')
        out.append(f'  <rect x="{sbx}" y="{y + 13}" width="{w_dk:.1f}" height="5.5" rx="2" fill="{t["purple"]}"/>')
        sa_col = f"{sa:5.1f}".replace(" ", "\u00a0")
        dk_col = f"{dk:5.1f}".replace(" ", "\u00a0")
        out.append(
            f'  <text x="{sbx + sbw + 10}" y="{y + 13}" font-family="{FONT_MONO}" font-size="9" fill="{t["text"]}">'
            f'<tspan fill="{t["teal"]}" font-weight="700">{sa_col}</tspan>'
            f'<tspan fill="{t["muted"]}"> ({err}) · </tspan>'
            f'<tspan fill="{t["purple"]}" font-weight="700">{dk_col}</tspan>'
            f'<tspan fill="{t["muted"]}"> GB/s</tspan></text>'
        )

    out.append(
        f'  <text x="20" y="590" font-family="{FONT_SANS}" font-size="9.4" fill="{t["muted"]}">'
        "Note: 16 MB sampling converges at 32 KB touched (0.01%–0.03% actual error). On a non-repeated 5.09 MB heterogeneous repo corpus (Rust, JSON, Markdown, Python, 6 languages),</text>"
    )
    out.append(
        f'  <text x="20" y="604" font-family="{FONT_SANS}" font-size="9.4" fill="{t["muted"]}">'
        "estimate_sampled achieves 0.21%–0.47% actual error (within 1% CI95) across all 6 architectures. 512 MB disk benchmarks read heterogeneous repo content via pread (~1 MB RAM).</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    builders = [
        ("architecture", build_architecture),
        ("benchmarks-vs-hf", build_vs_hf),
        ("benchmarks-dual-path", build_dual_path),
    ]
    for stem, fn in builders:
        for theme in ("light", "dark"):
            svg = fn(theme)
            ET.fromstring(svg)
            path = ASSETS / f"{stem}-{theme}.svg"
            path.write_text(svg, encoding="utf-8")
            print(f"Wrote {path.relative_to(ROOT)} ({len(svg):,} bytes)")


if __name__ == "__main__":
    main()
