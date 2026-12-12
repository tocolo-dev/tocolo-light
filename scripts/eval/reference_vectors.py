"""Generate raw-content known answers with Python tiktoken 0.14.0, tokenizers 0.22.2 sentencepiece 0.2.3 and mistral-common 1.13.1."""

import json
import sys
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[2]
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
exact = {
    row["artifact"]
    for row in json.loads((root / "data/models.json").read_bytes())
    if row["backend"] == "artifact"
}
gold = {}
for name in ("cl100k_base", "o200k_base"):
    enc = tiktoken.get_encoding(name)
    gold[name] = [len(enc.encode_ordinary(t)) for t in texts]
for repo, pin in json.loads((root / "data/artifacts.json").read_text()).items():
    if repo == "thinkingmachines/h200k_base_chat":
        # The SDK uses backtracking on H200K. Python tiktoken's ordinary BPE
        # differs on some inputs even with the same published ranks.
        report = json.loads((root / "docs/evidence/inkling-parity.json").read_bytes())
        gold[pin["sha256"]] = report["families"]["h200k_base_chat"]["suites"][
            "regression_vectors"
        ]["tinker_counts"]
        continue
    if pin.get("asset_only") and repo not in exact:
        continue  # Evaluated against the common proxy cohort reference suite.
    key = pin["sha256"]
    if key in gold:
        continue
    if pin.get("format") == "deberta_transformers_5_23":
        from deberta_reference import deberta_tokenizer

        tokenizer = deberta_tokenizer(cache / key)
        gold[key] = [
            len(tokenizer.encode(t, add_special_tokens=False).ids) for t in texts
        ]
        continue
    if pin.get("format") == "sentencepiece":
        import sentencepiece

        sp = sentencepiece.SentencePieceProcessor(model_file=str(cache / key))
        gold[key] = [len(sp.encode(t)) for t in texts]
        continue
    if pin.get("format") == "tiktoken" and pin.get("chunking") in (None, "kimi"):
        from tiktoken.load import load_tiktoken_bpe

        enc = tiktoken.Encoding(
            name=repo,
            pat_str=pin["pattern"],
            mergeable_ranks=load_tiktoken_bpe(str(cache / key)),
            special_tokens={},
        )
        gold[key] = [len(enc.encode_ordinary(t)) for t in texts]
        continue
    if pin.get("format") == "tekken":
        from mistral_common.tokens.tokenizers.tekken import Tekkenizer

        tekken = Tekkenizer.from_file(cache / key)
        gold[key] = [len(tekken.encode(t, bos=False, eos=False)) for t in texts]
        continue
    enc = Tokenizer.from_file(str(cache / key))
    enc.no_padding()
    enc.no_truncation()
    gold[key] = [len(enc.encode(t, add_special_tokens=False).ids) for t in texts]
(root / "tests/fixtures/vectors.json").write_text(
    json.dumps(
        {"texts": texts, "counts": gold}, indent=2, ensure_ascii=False, sort_keys=True
    )
    + "\n"
)
