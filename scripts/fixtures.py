"""Refresh the binding contract only after reviewing an estimator change."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = (
    ROOT
    / "target/release"
    / ("tocolo-light.exe" if sys.platform == "win32" else "tocolo-light")
)


def main():
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", "tocolo-light"],
        cwd=ROOT,
        check=True,
    )
    names = subprocess.check_output([CLI, "--families"], text=True).splitlines()
    cases = [
        ("GPT-4o", "balanced", "hello world", 1),
        ("openai/gpt-4o", "full", "", 1),
        ("gpt-4", "fast", "this\0is\x00text", 1),
        ("Qwen/Qwen3-8B", "fast", "1234567890", 51),
        ("claude-sonnet-4-6", "balanced", "Hello 🌍! 你好，世界。\r\n", 130),
        ("gemini-2.5-flash", "full", "\u0000a\u0301🇰🇷𐐀", 131),
        ("meta-llama/Llama-3.1-8B-Instruct", "balanced", " ", 4096),
        ("mistral-large-latest", "fast", "😀", 65),
        ("deepseek-v4-pro", "full", "🪴😀你好", 45),
        ("google/gemini-3.1-pro-preview", "balanced", "🪴", 257),
    ]
    snippets = [
        'let x = format!("item-{}", i * 3);\n    ',
        "Time: 12:34.50 — ההודעה כאן! مرْحبًا.\n",
        '{"user_id": 427,"text":"a/b.d","ok":true}',
        "Le café est ouvert. ¿Dónde está? κόσμος ",
        "한글と日本語、漢字 และภาษาไทย 🧑🏽‍💻 ",
    ]
    for i, name in enumerate(names):
        cases.append(
            (
                name,
                ("fast", "balanced", "full")[i % 3],
                snippets[i % 5],
                [5, 53, 128][i % 3],
            )
        )
    for i, name in enumerate(names):
        cases.append((name, "tiny", snippets[i % 5], [2, 8, 140][i % 3]))
    cases.extend(
        [
            ("gpt-4o", "tiny", "hello world", 1),
            ("o200k", "tiny", "000000123", 31),
            ("llama3", "tiny", "한글", 79),
            ("gemma4", "tiny", " ", 512),
        ]
    )
    lines = []
    for name, mode, unit, n in cases:
        raw = unit.encode()
        result = json.loads(
            subprocess.check_output(
                [CLI, "-m", name, "--mode", mode, "--json"], input=raw * n
            )
        )
        assert result["quality"] == "estimate" and result["method"] == "tocolo-light-v1"
        parts = [
            name,
            mode,
            raw.hex() or "-",
            n,
            result["family"],
            result["tokens"],
            result["sampled_bytes"],
            result["total_bytes"],
        ]
        lines.append("\t".join(map(str, parts)))
    print(len(lines), "fixtures")
    (ROOT / "tests/contract.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
