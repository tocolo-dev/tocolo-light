"""Rebuild the initial v2 evaluation used as validation for the revised fit.

No scorer outputs are used when selecting the evaluation split. Raw texts
and individual reference counts stay under target/ and are never published.
"""

import hashlib
import json
import os
import random
import struct
import subprocess
import zipfile
from collections import Counter

from profiles import PROFILES, ROOT
from reference import oracle
from v2_benchmark import INITIAL
from v2_data import OUT, S, fragments, normalize, overlaps, protect
from v2_fit import INPUTS
from v2_runs import runs
from v2_sources import files

ALPACA = "2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419"
MLQA = "246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8"
PACKAGES = {
    "zod-4.4.3.tgz": "ee38f17f533fd500610685a483ae2f413c26f4eb33a51684314563c8d60f279c",
    "click-8.3.1": "b1edd845b77744e7dfd34e091445d7c9f7aaa4fb6551292367c762582c239cee",
    "chrono-0.4.45.crate": "1aa79e62e7697b8e29b513a68abacf485adcd1fe8284a4316c5ae868e6633327",
    "clap_builder-4.6.7.crate": "ec0797fb7aeb1406c84efac526901f7ec3ead2124f946b494e72879d4b54704d",
    "hashbrown-0.17.2.crate": "735eaa21a6a5ffb2e84362faaeb90c05ba8e19797ca30428478cb6ea3a4921bc",
    "rayon-1.12.0.crate": "fb39b166781f92d482534ef4b4b1b2568f42613b53e5b6c160e24cfbfa30926d",
}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected input {path.name}")
    return path


def alpaca():
    records = json.loads(checked(S / "alpaca_data.json", ALPACA).read_bytes())
    for item in random.Random(42671).sample(records, 15000):
        parts = [item["instruction"], item["input"]]
        yield "prompt", "en", "\n\n".join(part for part in parts if part)
        yield "response", "en", item["output"]


def mlqa():
    with zipfile.ZipFile(checked(S / "MLQA_V1.zip", MLQA)) as z:
        for lang in ("ar", "de", "en", "es", "hi", "vi", "zh"):
            path = f"MLQA_V1/test/test-context-{lang}-question-{lang}.json"
            articles = json.loads(z.read(path))["data"]
            paragraphs = [p for a in articles for p in a["paragraphs"] if p["qas"]]
            rng = random.Random("v2-mlqa-" + lang)
            for p in rng.sample(paragraphs, 640):
                yield "question", lang, rng.choice(p["qas"])["question"]
                yield "passage", lang, p["context"]


def code(packages=PACKAGES, seed=44119):
    rng = random.Random(seed)
    for package, sha in packages.items():
        for path, body in files(package, sha):
            if path.endswith(".ts") and "/src/" in path and not path.endswith(".d.ts"):
                language = "typescript"
            elif path.endswith(".py"):
                language = "python"
            elif path.endswith(".rs"):
                language = "rust"
            else:
                continue
            # Non-overlapping chunks from independent projects. Preserve whitespace.
            start = 0
            while start < len(body):
                size = rng.choice((256, 768, 2048, 8192, 16384))
                text = body[start : start + size]
                if len(text) >= 64:
                    yield package, language, text
                start += size


def previous():
    yield from protect()
    yield from runs()
    source = checked(OUT / "fit/texts.jsonl", INPUTS["texts.jsonl"])
    with source.open() as f:
        yield from map(json.loads, f)


def build(suites=INITIAL, generators=(alpaca, mlqa, code), exclude=previous):
    seen = set()
    blocked = set()
    for t in exclude():
        seen.add(normalize(t))
        blocked.update(fragments(t))
    for name, generate in zip(suites, generators, strict=True):
        current = OUT / name
        current.mkdir(parents=True, exist_ok=True)
        groups = []
        excluded = Counter()
        with (
            (current / "texts.jsonl").open("w") as out,
            (current / "texts.bin").open("wb") as binary,
        ):
            for kind, lang, text in generate():
                normalized = normalize(text)
                if not normalized or normalized in seen:
                    excluded["blank_or_duplicate"] += 1
                    continue
                if overlaps(text, blocked):
                    excluded["overlapping_passage"] += 1
                    continue
                seen.add(normalized)
                blocked.update(fragments(text))
                groups.append((name, kind, lang))
                print(json.dumps(text, ensure_ascii=False), file=out)
                b = text.encode()
                binary.write(struct.pack("<I", len(b)))
                binary.write(b)
        (current / "groups.json").write_text(json.dumps(groups))
        (current / "excluded.json").write_text(json.dumps(excluded, sort_keys=True))
        print(name, len(groups), excluded, flush=True)
        with (
            (current / "texts.jsonl").open("rb") as inp,
            (current / "labels.tsv").open("wb") as labels,
            (current / "methods.tsv").open("wb") as log,
        ):
            subprocess.run(
                oracle(),
                stdin=inp,
                stdout=labels,
                stderr=log,
                check=True,
                env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
            )
        with (current / "labels.tsv").open() as labels:
            if sum(len(row.split()) == len(PROFILES) for row in labels) != len(groups):
                raise ValueError("Wrong number of labels")
        for file in ("texts.jsonl", "groups.json", "labels.tsv"):
            print(file, hashlib.sha256((current / file).read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
