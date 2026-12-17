"""Keep disjoint requests for evaluating short-text algorithms."""

import json
import random

import pyarrow.parquet as pq
from app_inputs import DATA, LAB, NAME, previous, requests
from v2_holdout import build, checked

ASSISTANT = "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e"
CLINC = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
MBPP = "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f"
TEST = "requests9"


def exclude():
    yield from previous()
    with (LAB / NAME / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def assistant():
    # Evaluate a previously unused OpenAssistant partition. The upstream
    # name is "train". No row from this file enters any Light fit.
    archive = checked(DATA / "oasst-more.parquet", ASSISTANT)
    cols = ["text", "role", "lang", "deleted", "review_result"]
    table = pq.read_table(archive, columns=cols)
    assert len(table) == 84437
    items = [
        row
        for row in table.to_pylist()
        if not row["deleted"] and row["review_result"] and row["text"]
    ]
    for row in random.Random(31337).sample(items, 12000):
        role = {"prompter": "prompt", "assistant": "reply"}[row["role"]]
        yield role, row["lang"], row["text"]


def commands():
    data = json.loads(checked(DATA / "clinc.json", CLINC).read_bytes())
    for split in ("test", "oos_test"):
        for text, _ in data[split]:
            yield "clinc", split, text


def code():
    with checked(DATA / "mbpp.jsonl", MBPP).open() as f:
        for item in map(json.loads, f):
            yield "task", "en", item["text"]
            yield "solution", "python", item["code"]


def cases():
    yield from requests(additional=True)
    yield from commands()
    yield from code()
    yield from assistant()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TEST,), (cases,), exclude)
