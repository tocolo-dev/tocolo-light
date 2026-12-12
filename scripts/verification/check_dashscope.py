"""Offline qwen-max edit replay against a pinned, locally supplied DashScope SDK."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
# dashscope-sdk-python 6ecd574b90d3e02a2de3710032616d956fe14733
SDK = {
    "qwen_tokenizer.py": "a0ee3d948526834e906354652506719a08d2c266de056fa532195ae7705fa3f5",
    "tokenizer_base.py": "c5313b8a3fbe2ee7752f81e9f0ae8cac11ed697f036ee38f7830ee76477364ab",
}
VOCAB = "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"


def verified(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data


def revisions(seed):
    # Move markers through the 100,000-scalar packing limit. NFC can shrink
    # or expand text, and a newline can change the packing of earlier lines.
    base = "a " * 49_998 + "<|im_start|>" + " word" * 1000
    for prefix in ("", "aaaa", "e\u0301" * 4, "\u0344" * 2, "A\r\n"):
        yield prefix + base
    yield base[:90_042] + "\n" + base[90_042:]
    yield "x y\n" * 50_003
    yield base

    rng = random.Random(seed)
    edits = (
        "",
        " ",
        " word",
        "\t",
        "\n",
        "\r\n",
        "\x00",
        "\u0301",
        "\u0344",
        "\u1100\u1161",
        "한글",
        "e\u0301",
        "🚲",
        "🇰🇷",
        "a我",
        "123",
        "<|im_start|>",
        "<|im_end|>",
        "<|extra_204|>",
        "<|extra_205|>",
        "<|endoftext|>",
        "‘ſ",
        '":',
        "中",
        "\u200c",
    )
    for doc in (
        base,
        "a我 c. 한글\n" * 13_000,
        "aé " * 33_333 + "ab\n        e\u0301",
        "x y\n" * 50_003,
        "hello world " * 2_000,
        "e\u0301 \r\n" * 4_000,
    ):
        yield doc
        for _ in range(64):
            near = rng.choice(
                (0, 2048, 4096, 99_999, len(doc), rng.randrange(len(doc)))
            )
            pos = min(len(doc), max(0, near + rng.randint(-18, 18)))
            end = pos + rng.randrange(12)
            doc = doc[:pos] + rng.choice(edits) + doc[end:]
            yield doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sdk",
        type=Path,
        required=True,
        help="directory with the two pinned SDK files",
    )
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument(
        "--library", type=Path, required=True, help="trusted local Lexcount C library"
    )
    parser.add_argument("--seed", type=int, default=141323741)
    args = parser.parse_args()
    vocab = verified(args.cache / VOCAB, VOCAB)
    library = args.library.resolve(strict=True)
    with TemporaryDirectory(prefix="lexcount-dashscope-") as tmp:
        # Never import the supplied directory, an adjacent __init__.py, or
        # cached bytecode. Only the two digest-verified SDK modules are copied.
        package = Path(tmp) / "verified_dashscope"
        package.mkdir()
        (package / "__init__.py").touch()
        for name, digest in SDK.items():
            (package / name).write_bytes(verified(args.sdk / name, digest))
        ranks = Path(tmp) / "qwen.tiktoken"
        ranks.write_bytes(vocab)
        sys.path[:0] = [tmp, str(ROOT / "bindings/python")]
        import tiktoken
        from lexcount import Counter
        from verified_dashscope.qwen_tokenizer import QwenTokenizer

        sdk = QwenTokenizer(ranks)
        with Counter.from_artifact_bytes("qwen-max", vocab, library=library) as counter:
            for i, text in enumerate(revisions(args.seed), 1):
                tokens = len(sdk.encode(text))
                fresh = counter.text(text)
                updated = counter.recount(text)
                if fresh["tokens"] != tokens or updated != fresh:
                    raise ValueError(
                        f"seed {args.seed}, revision {i}: SDK {tokens}, fresh {fresh}, recount {updated}"
                    )
    print(
        json.dumps(
            {"seed": args.seed, "revisions": i, "tiktoken": tiktoken.__version__}
        )
    )


if __name__ == "__main__":
    main()
