"""Generate raw-content known answers with Python tiktoken 0.14.0, tokenizers 0.22.2 and sentencepiece 0.2.3."""

import json
import sys
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
cache = Path(sys.argv[1])
texts = [
    "",
    "hello world",
    "antidisestablishmentarianism",
    "お誕生日おめでとう",
    "你好，世界！",
    "مرحبا بالعالم",
    "👩🏽‍💻 café cafe\u0301",
    "def f(x):\n    return x**2\n",
    "<|endoftext|> [CLS] <think>hello</think>\u0000",
    "  \r\n  ",
    "100,000.005",
]
gold = {}
for name in ("cl100k_base", "o200k_base"):
    enc = tiktoken.get_encoding(name)
    gold[name] = [len(enc.encode_ordinary(t)) for t in texts]
for repo, pin in json.loads((root / "data/artifacts.json").read_text()).items():
    if pin.get("asset_only") and not repo.startswith("cohere-public/"):
        continue  # Evaluated against the common proxy cohort reference suite.
    key = pin["sha256"]
    if key in gold:
        continue
    if pin.get("format") == "sentencepiece":
        import sentencepiece

        sp = sentencepiece.SentencePieceProcessor(model_file=str(cache / key))
        gold[key] = [len(sp.encode(t)) for t in texts]
        continue
    enc = Tokenizer.from_file(str(cache / key))
    enc.no_padding()
    enc.no_truncation()
    gold[key] = [len(enc.encode(t, add_special_tokens=False).ids) for t in texts]
(root / "tests/fixtures/vectors.json").write_text(
    json.dumps({"texts": texts, "counts": gold}, indent=2, ensure_ascii=False) + "\n"
)
