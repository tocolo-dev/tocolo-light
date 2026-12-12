"""Replay the Korean raw-text count study using local tokenizer files only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import tokenizers
from tocolo import Counter

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "docs/evidence/korean-tokenizers.json"


def digest(values):
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify(pin, texts, assets, library, cache):
    model = pin["model"]
    repo = pin.get("artifact", model)
    if (
        not re.fullmatch(r"\w[\w.-]*/\w[\w.-]*", repo)
        or not re.fullmatch("[0-9a-f]{40}", pin["revision"])
        or not re.fullmatch("[0-9a-f]{64}", pin["sha256"])
    ):
        raise ValueError(f"invalid checkpoint pin for {model!r}")
    path = (
        cache / pin["sha256"]
        if cache is not None
        else assets / repo.replace("/", "_") / "tokenizer.json"
    )
    if path.stat().st_size != pin["size"]:
        raise ValueError(f"{model}: tokenizer size mismatch")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise ValueError(f"{model}: tokenizer SHA-256 mismatch")

    # Both engines see the exact bytes verified above, with no file reopen.
    reference = tokenizers.Tokenizer.from_buffer(data)
    reference.no_padding()
    reference.no_truncation()
    expected = [len(reference.encode(t, add_special_tokens=False).ids) for t in texts]
    if digest(expected) != pin["reference_counts_sha256"]:
        raise ValueError(f"{model}: reference count vector has changed")
    with Counter.from_tokenizer_bytes(model, "hf_json", data, library=library) as c:
        actual = c.text_batch(texts)
        for i, (text, count, batch) in enumerate(
            zip(texts, expected, actual, strict=True)
        ):
            single = c.text(text)["tokens"]
            if count != batch or count != single:
                raise ValueError(
                    f"{model} case {i}: reference {count}, batch {batch}, scalar {single}"
                )
    print(f"{model}: {len(texts)} matched, greeting {expected[1]}, NFD {expected[16]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--assets", type=Path, help="original 20-checkpoint snapshot root")
    source.add_argument("--cache", type=Path, help="Tocolo SHA-256 cache for all checkpoints")
    parser.add_argument(
        "--library", type=Path, required=True, help="native FFI library"
    )
    args = parser.parse_args()
    data = json.loads(EVIDENCE.read_bytes())
    texts, pins = data["cases"], data["checkpoints"]
    if tokenizers.__version__ not in (data["tokenizers"], "0.23.2", "0.23.3"):
        parser.error("use tokenizers 0.22.2, 0.23.2 or 0.23.3")
    if len(texts) != 128 or digest(texts) != data["cases_sha256"]:
        parser.error("missing or changed test inputs")
    if len(pins) != 20 or len({p["model"] for p in pins}) != 20:
        parser.error("expected 20 distinct checkpoints in the original study")
    if args.cache is not None:
        pins = pins + data["additional_checkpoints"]
        providers = json.loads((ROOT / "tests/fixtures/korean_text.json").read_bytes())[
            "providers"
        ]
        reviewed = {
            m["id"]
            for m in json.loads((ROOT / "data/models.json").read_bytes())
            if m["provider"] in providers and m["backend"] == "artifact"
        }
        if len(pins) != len(reviewed) or {p["model"] for p in pins} != reviewed:
            parser.error("Korean study must cover every reviewed checkpoint once")

    try:
        library = args.library.resolve(strict=True)
        for pin in pins:
            verify(pin, texts, args.assets, library, args.cache)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{len(pins) * len(texts)} checkpoint/input pairs matched in both paths")


if __name__ == "__main__":
    main()
