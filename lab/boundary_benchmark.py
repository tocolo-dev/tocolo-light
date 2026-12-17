"""Measure the frozen boundary models, with input and family order controls."""

import argparse
import json
import random
import subprocess

from boundary_labels import OUT, PROFILES_USED, SUITES
from energy import (
    GROUPS,
    MILLIS,
    MODEL,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
)
from profiles import PROFILES
from v2_benchmark import FRESH, LAB, inputs, native

NATIVE = OUT / "native"
OPS = (
    "fast",
    "balanced",
    "regular",
    "single",
    "direct",
    "direct8",
    "paired",
    "paired2k",
    "adaptive",
    "corrected",
    "corrected8",
    "dense",
    "tagged",
)
TABLES = (
    "single",
    "paired",
    "direct",
    "direct8",
    "corrected",
    "corrected8",
    "dense",
    "tagged",
)
JOBS = (
    ("mix", MODEL),
    ("mix", "gpt-4"),
    ("shuffled", MODEL),
    ("shuffled", "gpt-4"),
    ("shuffled", "alternate"),
    ("512", MODEL),
    ("8192", MODEL),
    ("32000", MODEL),
    ("128000", MODEL),
    ("new", MODEL),
    ("new", "gpt-4"),
)


def tables():
    return {
        p.name: digest(p)
        for i in PROFILES_USED
        for name in TABLES
        for p in [OUT / f"{name}-{PROFILES[i][0]}.bin"]
    }


def files(group, model):
    if group == "new":
        return [OUT / f"{name}.json" for name in SUITES]
    if group == "shuffled":
        return [OUT / "shuffled.json"] * (2 if model == "alternate" else 1)
    return list(inputs(GROUPS[group]))


def shuffle(texts):
    order = list(range(len(texts)))
    random.Random(142708).shuffle(order)
    return [texts[i] for i in order]


def prepare_sets(suites):
    import tiktoken

    enc = [tiktoken.get_encoding(f"{PROFILES[i][0]}_base") for i in PROFILES_USED]
    for name in suites:
        d = LAB / name
        texts = []
        with (d / "texts.jsonl").open() as raw, (d / "labels.tsv").open() as labels:
            for line, row in zip(raw, labels, strict=True):
                text = json.loads(line)
                for i, tokenizer in zip(PROFILES_USED, enc, strict=True):
                    if len(tokenizer.encode_ordinary(text)) != int(row.split()[i]):
                        raise ValueError(f"Reference mismatch in {name}")
                texts.append(text)
        put(OUT / f"{name}.json", json.dumps(texts, ensure_ascii=False).encode())
        print(name, len(texts), flush=True)


def prepare():
    prepare_sets(SUITES)
    mix = [s for file in inputs(FRESH) for s in json.loads(file.read_bytes())]
    assert len(mix) % 2 == 1
    put(OUT / "shuffled.json", json.dumps(shuffle(mix), ensure_ascii=False).encode())


def build():
    light = private_crate(NATIVE, boundary=True)
    return native(True, folder=NATIVE, light=light, source="boundary_bench.rs")


def run(task):
    exe = build()
    if task == "build":
        return
    if task == "test":
        subprocess.run(
            ["cargo", "test", "--release", "--offline", "-p", "tocolo-light", "--lib"],
            cwd=NATIVE,
            check=True,
        )
        return
    pilot = task == "pilot"
    folder = OUT / task
    folder.mkdir(parents=True, exist_ok=True)
    hashes = tables()
    read = meter()
    trials = JOBS[:5] if pilot else JOBS
    for index in range(1 if pilot else PROCESSES):
        for group, model in trials[index:] + trials[:index]:
            print(model, end=" ", flush=True)
            data = observe(
                group,
                str(exe),
                index,
                read,
                2 if pilot else ROUNDS,
                25 if pilot else MILLIS,
                files(group, model),
                OPS,
                model,
            )
            data["tables"] = hashes
            (folder / f"{group}-{model}-{index}.json").write_text(json.dumps(data))
    if tables() != hashes:
        raise ValueError("Weights changed while measuring")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("prepare", "build", "test", "pilot", "measure")
    )
    for task in cli.parse_args().tasks:
        if task == "prepare":
            prepare()
        else:
            run(task)
