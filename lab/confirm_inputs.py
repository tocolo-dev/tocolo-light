"""Independent evaluation on exam problems, API fragments and Unicode sequences."""

import json
import random

import machine_inputs
from app_inputs import DATA
from v2_benchmark import LAB
from v2_holdout import build, checked

SUITE = "confirm16"
SOURCES = {
    "math.jsonl": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    "stripe.json": "7cff4cc46d0654101a36a3302f7544640f5f73e4f3cad6f264f0e23c19fa1776",
    "emoji-test.txt": "24f0c534e86cf142e2496953e8f0e46a3e702392911eddcd29c6cced85139697",
}


def source(name):
    return checked(DATA / "confirm" / name, SOURCES[name])


def exclude():
    yield from machine_inputs.exclude()
    with (LAB / machine_inputs.TRAIN / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def math_cases():
    with source("math.jsonl").open() as f:
        rows = list(map(json.loads, f))
    assert len(rows) == 500 and len({r["unique_id"] for r in rows}) == 500
    for j, r in enumerate(rows):
        yield "math_problem", j, r["problem"]
        yield "math_solution", j, r["solution"]


def api_cases():
    spec = json.loads(source("stripe.json").read_bytes())
    schemas = spec["components"]["schemas"]
    paths = spec["paths"]
    assert len(schemas) == 1538 and len(paths) == 431

    def compact(name, item):
        return json.dumps({name: item}, ensure_ascii=False, separators=(",", ":"))

    # The randomized order prevents the first alphabetical prefix from
    # always winning when long boilerplate forces an overlap exclusion.
    items = []
    for j, (name, schema) in enumerate(schemas.items()):
        items.append(("api_schema", j, compact(name, schema)))
    for j, (name, item) in enumerate(paths.items(), start=len(schemas)):
        items.append(("api_path", j, compact(name, item)))
    random.Random(49130).shuffle(items)
    yield from items


def emoji_cases():
    sequences = []
    for line in source("emoji-test.txt").read_text().splitlines():
        raw = line.partition("#")[0].strip()
        if raw:
            ids, status = raw.split(";")
            if status.strip() == "fully-qualified":
                sequences.append("".join(chr(int(h, 16)) for h in ids.split()))
    assert len(sequences) == len(set(sequences)) == 3781
    rng = random.Random(236610)
    rng.shuffle(sequences)
    # Each sequence belongs to exactly one attempted case. A single
    # sequence can contain multiple Unicode scalar values.
    for j, s in enumerate(sequences[:1024]):
        yield "emoji_single", j, s
    pos = 1024
    while pos < len(sequences):
        n = rng.randint(4, 27)
        yield "emoji_group", pos, "".join(sequences[pos : pos + n])
        pos += n


def cases():
    yield from math_cases()
    yield from api_cases()
    yield from emoji_cases()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    build((SUITE,), (cases,), exclude)
