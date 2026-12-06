"""Replay the pinned Ergo template and Google local SDK on the checked-in structured requests."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    import google.genai._local_tokenizer_loader as loader
    from google.genai.local_tokenizer import LocalTokenizer
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ergo-template", type=Path, required=True)
    args = parser.parse_args()
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    root = ROOT / "tests/fixtures"
    ergo = pins["Amazon-FMR/Ergo"]
    template = args.ergo_template.read_bytes()
    assert hashlib.sha256(template).hexdigest() == ergo["user_template"]["sha256"]
    render = _compile_jinja_template(template.decode()).render
    data = (args.cache / ergo["sha256"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == ergo["sha256"]
    tokenizer = Tokenizer.from_buffer(data)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    for row in json.loads((root / "ergo_chat.json").read_bytes()):
        text = render(**row["request"], tools=None, add_generation_prompt=True)
        assert (
            len(tokenizer.encode(text, add_special_tokens=False).ids) == row["tokens"]
        )
    google = pins["google/gemma_pytorch"]
    data = (args.cache / google["sha256"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == google["sha256"]
    with patch.object(loader, "_load_file", return_value=data):
        sdk = LocalTokenizer("gemini-2.5-pro")
    for row in json.loads((root / "gemini_chat.json").read_bytes()):
        req = dict(row["request"])
        contents = req.pop("contents")
        assert sdk.count_tokens(contents, config=req).total_tokens == row["tokens"]
    print("Structured request references passed")


if __name__ == "__main__":
    main()
