"""Independent database questions, query text and scientific title evaluation."""

import json
import random

import pyarrow.parquet as pq
from app_inputs import DATA
from query_inputs import LAB, TRAIN, protected
from v2_holdout import build, checked

TEST = "syntax13"
FILES = {
    "bird.jsonl": "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606",
    "gretel.parquet": "f2056edcd897db59c89d12bde149a36d4e242ac0d2c6d4d42b1f2bc764318993",
    "scidocs.parquet": "e1855cbf47a19e4ff1fc870674c3c441bc5a32a76ecc151851d4452a9aa43a28",
}


def exclude():
    yield from protected()
    with (LAB / TRAIN / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def source(name):
    return checked(DATA / "transfer13" / name, FILES[name])


def cases():
    with source("bird.jsonl").open() as stream:
        rows = list(map(json.loads, stream))
    assert len(rows) == 500
    for j, row in enumerate(rows):
        yield "bird_sql", j, row["SQL"]
        yield "bird_question", j, row["question"]
    names = ("sql", "sql_prompt", "sql_context", "sql_explanation")
    queries = pq.read_table(source("gretel.parquet"), columns=list(names))
    assert len(queries) == 5851
    for j, row in enumerate(queries.to_pylist()):
        for field in names:
            yield "gretel_" + field, j, row[field]
    science = pq.read_table(source("scidocs.parquet"), columns=["title", "text"])
    assert len(science) == 25657
    # Draw abstracts for a fixed subset to bound the length of the test.
    selected = set(random.Random(2647).sample(range(len(science)), 1024))
    for j, row in enumerate(science.to_pylist()):
        yield "scidocs_title", j, row["title"]
        if j in selected:
            yield "scidocs_text", j, row["text"] or ""


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TEST,), (cases,), exclude)
