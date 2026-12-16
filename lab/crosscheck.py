"""Verify local OpenAI benchmark labels with a separately installed tiktoken."""

import json
import sys
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[1] / "target/lab"
encodings = [tiktoken.get_encoding(name) for name in ("o200k_base", "cl100k_base")]


def check(name):
    folder = ROOT / name
    if name == "tokenx":
        pairs = ((r[2], [r[3]]) for r in json.loads((folder / "data.json").read_text()))
    else:
        pairs = zip(
            (json.loads(line) for line in (folder / "texts.jsonl").open()),
            (
                list(map(int, line.split()[:2]))
                for line in (folder / "labels.tsv").open()
            ),
            strict=True,
        )
    counts = 0
    for i, (doc, expected) in enumerate(pairs):
        for enc, label in zip(encodings, expected):
            actual = len(enc.encode_ordinary(doc))
            if actual != label:
                raise ValueError((name, i, enc.name, actual, label))
            counts += 1
    print(f"{name}: matched {counts} counts against tiktoken {tiktoken.__version__}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["test", "external", "long", "english", "tokenx"]:
        check(name)
