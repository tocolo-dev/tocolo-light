"""Independent sources for a raw-text test after command training."""

import json
import random

import pyarrow.parquet as pq
from app_inputs import DATA, LAB
from command_inputs import STRESS, TRAIN, both_forms
from v2_holdout import build, checked

TEST = "transfer11"
FILES = {
    "aya.parquet": "f36f666c4da96cc09bd6934de5e8259ba8a084f05cb992f10849519a9a409635",
    "ultrachat.parquet": "c18fd6e77395577652bdefbc5a87044ea799e989451ecfca5c6cf977ae5c6f70",
    "xnli.parquet": "599e3a0191403f19cbe802afdf69841152000b41eaed725e4f463d432c0ffb49",
    "api.github.com.json": "8895ab12ed54e05952c7af35b66572cf05c3ac7b810f7dd38fd0d6a64eba31db",
}


def previous():
    yield from both_forms()
    for folder in (TRAIN, STRESS):
        with (LAB / folder / "texts.jsonl").open() as f:
            yield from map(json.loads, f)


def file(key):
    return checked(DATA / key, FILES[key])


def tasks():
    aya = pq.read_table(file("aya.parquet"))
    assert len(aya) == 1750
    for row in aya.to_pylist():
        yield "instruction", row["language"], row["inputs"]
        yield "answer", row["language"], row["targets"]


def parallel():
    table = pq.read_table(file("xnli.parquet"))
    assert len(table) == 5010
    ids = random.Random(116544).sample(range(len(table)), 1024)
    for j, row in enumerate(table.take(ids).to_pylist()):
        if j < 512:
            cases = row["premise"].items()
        else:
            arrays = row["hypothesis"]
            cases = zip(arrays["language"], arrays["translation"], strict=True)
        for lang, s in cases:
            yield "premise" if j < 512 else "hypothesis", lang, s


def dialogs():
    # Reserve non-overlapping rows for single turns and whole histories.
    table = pq.read_table(file("ultrachat.parquet"), columns=["messages"])
    assert len(table) == 23110
    indices = random.Random(861388).sample(range(len(table)), 3512)
    for j, row in enumerate(table.take(indices).to_pylist()):
        turns = row["messages"]
        if j < 3000:
            assert turns[0]["role"] == "user" and turns[1]["role"] == "assistant"
            yield "prompt", "en", turns[0]["content"]
            yield "reply", "en", turns[1]["content"]
        else:
            yield (
                "history",
                "json",
                json.dumps(turns, ensure_ascii=False, separators=(",", ":")),
            )


def api():
    description = json.loads(file("api.github.com.json").read_bytes())
    assert len(description["paths"]) == 858
    assert len(description["components"]["schemas"]) == 1027
    for kind, items in (
        ("operation", description["paths"]),
        ("schema", description["components"]["schemas"]),
    ):
        for key, spec in items.items():
            yield (
                kind,
                "json",
                json.dumps({key: spec}, ensure_ascii=False, separators=(",", ":")),
            )


def cases():
    yield from tasks()
    yield from parallel()
    yield from dialogs()
    yield from api()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TEST,), (cases,), previous)
