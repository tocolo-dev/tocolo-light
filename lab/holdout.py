"""Materialize independent evaluation data. Never import this from a fitter."""

import gzip
import json
import tarfile
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from random import Random

from corpus import OUT, add, data, seen, write
from profiles import PROFILES, ROOT

BENCH = ROOT / "target/bench"
DIGESTS = {
    "databricks-dolly-15k.jsonl": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
    "xquad.tar.gz": "c10cc12b21c523457273e52f5f7e6736aaf9fb758e484289ca2a5428a77561a8",
    "HumanEval.jsonl.gz": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    "mt_bench.jsonl": "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    "memchr-2.8.4.crate": "4566d79b1fa17cb1520b5ec00f8d8865b2121b8e2e27a6ebbac504f45d86eb36",
    "regex-1.13.2.crate": "9807af0e638c12e753aa1b4e601791bf2a8f71274023c8bbeec12fc149950857",
    "serde_json-1.0.157.crate": "debc07d7854b58dfc9e9b75c1ed833dbc8fa7e5a1458fc0c7e33d217567eb9cc",
    "tokio-1.54.1.crate": "b52fd3255258d26fac7264ab5a76b53c13367136dc011d3d6ad4f8ed070396a3",
}


def checked(name):
    path = BENCH / name
    if sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected file: {name}")
    return path


def external():
    # Each chat turn is a separate string. No chat templates or accounting.
    for line in checked("mt_bench.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        for turn in record["turns"]:
            add("external", "chat", record["category"], turn)
    for line in gzip.decompress(
        checked("HumanEval.jsonl.gz").read_bytes()
    ).splitlines():
        record = json.loads(line)
        add("external", "python", record["task_id"], record["prompt"])
    # One question per paragraph avoids over-weighting short strings.
    with tarfile.open(checked("xquad.tar.gz")) as ar:
        for name in sorted(ar.getnames()):
            if not name.endswith(".json"):
                continue
            language = name.split(".")[-2]
            for article in json.load(ar.extractfile(name))["data"]:
                for p in article["paragraphs"]:
                    add("external", "passage", language, p["context"])
                    add("external", "question", language, p["qas"][0]["question"])


def long_inputs():
    rng = Random("long-001")
    for file in sorted(n for n in DIGESTS if n.endswith(".crate")):
        with tarfile.open(checked(file)) as ar:
            for suffix, kind in [(".md", "markdown"), (".rs", "rust")]:
                # Independent, non-overlapping cuts of the largest 12 files.
                names = sorted(
                    (
                        m
                        for m in ar
                        if m.isfile() and m.name.endswith(suffix) and m.size >= 1400
                    ),
                    key=lambda m: (-m.size, m.name),
                )[:12]
                for member in names:
                    body = ar.extractfile(member).read().decode()
                    start = 0
                    while start + 1200 <= len(body):
                        width = rng.choice((1536, 3072, 8192, 16384))
                        add("long", kind, member.name, body[start : start + width])
                        start += width
                        if start >= 28000:
                            break
    # Fixed-size mixed documents mimic a prompt with examples, code and logs.
    # Every component comes exclusively from this split. Report separately.
    items = [r[3] for r in data if r[1] == "rust"]
    prose = [r[3] for r in data if r[1] == "markdown"]
    for _ in range(48):
        body = rng.choice(prose) + "\n\n```rust\n" + rng.choice(items) + "\n```\n"
        values = [
            {
                "id": rng.randrange(10**8),
                "elapsed": rng.random(),
                "ok": bool(rng.getrandbits(1)),
            }
            for _ in range(rng.choice([16, 48, 96]))
        ]
        blocks = [body, json.dumps(values, indent=rng.choice([None, 2]))]
        rng.shuffle(blocks)
        add("long", "mixed", "generated", "\n\n".join(blocks))


def english():
    # Score plain requests and replies separately, without templates or special
    # tokens. Process all requests first so repeated replies cannot displace one.
    records = [
        json.loads(line)
        for line in checked("databricks-dolly-15k.jsonl").read_bytes().splitlines()
    ]
    for i, record in enumerate(records):
        text = record["instruction"]
        context = record["context"]
        if context:
            text += "\n\n" + context
        if text.strip():
            add("english", "context" if context else "standalone", str(i), text)
    for i, record in enumerate(records):
        text = record["response"]
        if text.strip():
            add("english", "response", str(i), text)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["external", "long", "english"])
    args = parser.parse_args()
    # Exclude exact repeats of any development or validation item.
    prior = ["train", "test"]
    if args.split == "english":
        prior.extend(["external", "long"])
    for name in prior:
        with (OUT / name / "texts.jsonl").open() as source:
            seen.update(json.loads(line) for line in source)
    {"external": external, "long": long_inputs, "english": english}[args.split]()
    print(Counter(r[1] for r in data), flush=True)
    write(args.split, PROFILES)


if __name__ == "__main__":
    main()
