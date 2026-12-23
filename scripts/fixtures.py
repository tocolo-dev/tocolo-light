"""Check frozen CLI outputs. Write them only after reviewing an estimator change."""

import argparse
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


def vectors(names):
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
    current = cases + [
        (name, "selective", snippets[i % 5], [1, 13, 108, 801][i % 4])
        for i, name in enumerate(names)
    ] + [
        ("universal", "selective", "", 1),
        ("universal", "balanced", "\ufeffcafé 🧩\r\n", 70),
        ("universal", "full", "x\u0000y\u3000", 53),
        ("universal", "tiny", "alpha βγ", 512),
        ("universal", "fast", "🌏", 8193),
        ("universal", "selective", "あ", 43691),
        ("glm5", "selective", "0123456789", 51),
        ("gpt-4o", "selective", "中_0", 819),
    ]
    return cases, current


def render(cases, legacy):
    lines = []
    for name, mode, unit, n in cases:
        raw = unit.encode()
        text = raw * n

        def run(*args, data=text):
            return subprocess.check_output([CLI, *args], input=data)

        args = ["-m", name, "--mode", mode, "--json"]
        if legacy:
            args.append("--v1")
        result = json.loads(run(*args))
        method = "tocolo-light-v1" if legacy else "tocolo-light-v3"
        if (result["quality"], result["method"], result["mode"]) != ("estimate", method, mode):
            raise ValueError(f"Unexpected CLI result for {name} in {mode}")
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
        if not legacy:
            full = json.loads(run("-m", name, "--mode", "full", "--json"))["tokens"]
            spread = json.loads(run("--range", "--mode", mode, "--json"))
            limit = full // 2
            cut = run("-m", name, "--truncate", str(limit))
            if not text.startswith(cut):
                raise ValueError(f"CLI returned a non-prefix for {name}")
            msg = json.dumps([{"role": "user", "content": unit * n}]).encode()
            chat = json.loads(run(*args, "--chat", data=msg))
            parts.extend([full, spread["low"], spread["median"], spread["high"],
                          limit, len(cut), chat["tokens"]])
        lines.append("\t".join(map(str, parts)))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Replace both reviewed fixture files")
    args = parser.parse_args()
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--offline", "--bin", "tocolo-light",
         "--target-dir", ROOT / "target"],
        cwd=ROOT,
        check=True,
    )
    names = subprocess.check_output([CLI, "--families"], text=True).splitlines()
    previous, current = vectors(names)
    outputs = {
        "contract.tsv": render(previous, True),
        "contract-v3.tsv": render(current, False),
    }
    for filename, text in outputs.items():
        file = ROOT / "tests" / filename
        if args.write:
            file.write_text(text, encoding="utf-8", newline="\n")
        elif file.read_text(encoding="utf-8") != text:
            raise SystemExit(f"CLI disagrees with {filename}. Review the change before using --write.")
        print(filename, len(text.splitlines()), "fixtures")


if __name__ == "__main__":
    main()
