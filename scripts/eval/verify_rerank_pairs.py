"""Recompute the reranker fixtures offline, without Tocolo or model weights.

Use --list-sources to show the local path and pinned URL for each required
file. Supply the SHA-256 cache of tokenizer.json files via --cache. Stage the
templates and model card under --sources/<organization>/<checkpoint>/.
The only dependencies are tokenizers (see the fixture) and Jinja2 3.1.6.
"""

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
from jinja2 import StrictUndefined
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_PAIRS = {
    "kure_nano",
    "bge_m3",
    "minilm_v2",
    "mmarco_minilm_v2",
    "gte_multilingual",
    "gte_modernbert",
    "hs_rerank_1",
}
QWEN = "qwen3_transformers_default"
LLAMA = "llama_nemotron_v2"
VOYAGE = "voyage_sum"


def read(path):
    return json.loads((ROOT / path).read_bytes())


def checked(path, digest, size=None):
    raw = path.read_bytes()
    if size is not None and len(raw) != size:
        raise ValueError(f"Wrong file length for {path}")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return raw.decode()


def oracle(tokenizer, recipe, source):
    # KURE Nano's saved tokenizer truncates long inputs by default.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    if recipe == VOYAGE:
        # Voyage's SDK counts a list of independent strings, repeating the
        # query for each document. No cross-field merges are possible.
        return lambda q, d: sum(map(len, tokenizer.encode_batch([q, d])))
    if recipe in SEQUENCE_PAIRS:
        return lambda q, d: len(tokenizer.encode(q, d, add_special_tokens=True))

    if recipe == LLAMA:
        # Check the model card as data. Never execute a checkpoint's Python.
        if r'return f"question:{q} \n \n passage:{p}"' not in source:
            raise ValueError("Unknown Llama Nemotron format")
        return lambda q, d: len(
            tokenizer.encode(f"question:{q} \n \n passage:{d}", add_special_tokens=True)
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, undefined=StrictUndefined
    )
    template = env.from_string(source)

    def render(query, document):
        messages = [
            {"role": "query", "content": query},
            {"role": "document", "content": document},
        ]
        return template.render(messages=messages, add_generation_prompt=False)

    def length(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    if recipe == QWEN:
        # The model card encodes three pieces independently. Locate the static
        # boundaries on an empty pair, since inputs can contain literal markers.
        empty = render("", "")
        start = empty.index("<Instruct>: ")
        end = empty.index("<|im_end|>", start)
        suffix = empty[end:]
        fixed = length(empty[:start]) + length(suffix)
        return lambda q, d: fixed + length(render(q, d)[start : -len(suffix)])
    return lambda q, d: length(render(q, d))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument(
        "--sources", type=Path, default=ROOT / "target/verification/rerank"
    )
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    fixture = read("tests/fixtures/rerank_pairs.json")
    ref = fixture["reference"]
    pins = read("data/artifacts.json")
    models = {m["id"]: m for m in read("data/models.json") if m["task"] == "reranking"}
    # Qwen3 and KURE Base have byte-identical templates. Check the
    # template file independently for every checkpoint that uses one.
    hashes = {
        "kure_base_default": ref["template_sha256"],
        QWEN: ref["template_sha256"],
        "nemotron_3_5_default": ref["nemotron_3_5_default"]["sha256"],
        "nemotron_agent_default": ref["nemotron_agent_default"]["sha256"],
        LLAMA: ref[LLAMA]["sha256"],
    }
    if tokenizers.__version__ not in ref["tokenizers"]:
        parser.error(f"Expected tokenizers from {ref['tokenizers']}")

    for group in fixture["groups"]:
        recipe, digest, edge = group["recipe"], group["sha256"], group["boundary"]
        window = edge["window"]
        cases = list(zip(fixture["pairs"], group["counts"], strict=True))
        for offset in (-1, 0, 1):
            document = edge["fragment"] * (edge["repeats"] + offset)
            cases.append(((edge["query"], document), window + offset))

        for model, revision in group["models"]:
            row = models.pop(model)
            repo = row["artifact"]
            pin = pins[repo]
            if (revision, digest) != (pin["revision"], pin["sha256"]):
                raise ValueError(f"Tokenizer pin mismatch for {model}")
            if row["limits"]["context_window"] != window:
                raise ValueError(f"Context mismatch for {model}")
            url = f"https://huggingface.co/{repo}/resolve/{revision}"
            path = args.cache / digest
            filename = "README.md" if recipe == LLAMA else "chat_template.jinja"
            local = args.sources / repo / filename
            uses_file = recipe not in SEQUENCE_PAIRS and recipe != VOYAGE
            if args.list_sources:
                print(digest, path, f"{url}/tokenizer.json", sep="\t")
                if uses_file:
                    print(hashes[recipe], local, f"{url}/{filename}", sep="\t")
                continue
            source = checked(local, hashes[recipe]) if uses_file else None
            raw = checked(path, digest, pin["bytes"])
            count = oracle(tokenizers.Tokenizer.from_str(raw), recipe, source)
            for index, ((query, document), expected) in enumerate(cases):
                actual = count(query, document)
                if actual != expected:
                    raise ValueError(
                        f"{model} case {index}: expected {expected}, got {actual}"
                    )
            print(f"{model}: {len(cases)} counts matched, including {window} ± 1")
    if models:
        raise ValueError(f"Missing rerankers in fixture: {sorted(models)}")


if __name__ == "__main__":
    main()
