"""Unlabeled transfer set for checking bias adjustments with a fixed scorer."""

import json

import fresh
import reserve
import stand_inputs
import transfer
from build import digest
from cache_lab import HERE, LAB

SEED = 60815427
FOLDER = LAB / "balance-inputs"
LARGE = ("forum", "articles", "rust", "dialogues")
GROUPS = (*LARGE, "requests", "sql", "commands")
CRATES = {
    "anstream-1.0.1": "85c097ce94629611e0a15ef1078a2fe2ce3b4a0f4b44708e85eeb09dd5f188eb",
    "anyhow-1.0.105": "2cb931c189b85683d69a5cfad41d4d418671e1ac413dd209f3f2fc31e3cfd902",
    "base64-0.22.1": "72b3254f16251a8381aa12e40e3c4d2f0199f8c6508fbecb9d91f575e0fbb8c6",
    "bstr-1.14.0": "a680398c10c7bc0488067c4612226ea905a85f607134b69f3068d505d58c4214",
    "bytemuck-1.25.2": "95832e849adfb21180ccb6826a99da14e5d266ae5c2e668e1602cf234f153797",
    "cc-1.14.0": "e2c83b047f9bcb5587644e37662f4d130495e397921920a78a9f7508bb9f9fc9",
    "proc-macro2-1.0.107": "985e7ec9bb745e6ce6535b544d84d6cd6f7ad8bd711c398938ae983b91a766d9",
    "semver-1.0.28": "8a7852d02fc848982e0c167ef163aaff9cd91dc640ba85e263cb1ce46fae51cd",
}


def exclusions():
    yield from stand_inputs.seen()
    for g in stand_inputs.GROUPS:
        yield from json.loads(stand_inputs.path(g).read_bytes())


def articles():
    # The seventh draw reserves a single field per paragraph and blocks
    # translations of that paragraph even for records it does not use.
    prior = json.loads(stand_inputs.path("passages", True).read_bytes())
    used = {item for _, item in prior}
    _, paragraphs = stand_inputs.parallel()
    for lang, item, text in paragraphs:
        if item not in used:
            yield lang, item, text


def forum():
    with reserve.field_inputs.path("corpus.jsonl").open() as f:
        rows = list(map(json.loads, f))
    for i in reserve.unused(len(rows), 47264, 5000, 1024)[9000:15000]:
        text = rows[i]["text"]
        if 512 < len(text.encode()) <= 4096:
            yield "post", i, text


def rust():
    for name, i, text in reserve.code(CRATES):
        if len(text.encode()) > 512:
            yield name, i, text


def dialogues():
    for i, turns in transfer.chat(14000, 14350):
        text = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
        if 4096 < len(text.encode()) <= 131072:
            yield "history", i, text


def requests():
    # No unused assistant prompt trees survived the exclusions. Reserve
    # another slice of complete histories and take only the first message.
    end = len(reserve.unused(23110, 861388, 3512, 1800))
    for i, turns in transfer.chat(14350, end):
        text = turns[0]["content"]
        if 128 < len(text.encode()) <= 512:
            yield "user", i, text


def sql():
    rows = json.loads(reserve.field_inputs.path("sql.json").read_bytes())
    for i in reserve.unused(len(rows), 1532, 6400, 1024)[6000:18000]:
        item = {k: rows[i][k] for k in ("context", "question", "answer")}
        text = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
        if 128 < len(text.encode()) <= 512:
            yield "record", i, text


def commands():
    used = {i for _, i in json.loads(fresh.input_file("commands", True).read_bytes())}
    for rows in fresh.commands():
        if rows[0][1] not in used and max(len(t.encode()) for _, _, t in rows) <= 512:
            yield rows


def path(group, ids=False):
    info = json.loads((HERE / "balance_inputs.json").read_bytes())["inputs"][group]
    p = FOLDER / (group + ("-ids" if ids else "") + ".json")
    assert digest(p) == info["ids_sha256" if ids else "text_sha256"]
    return p


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    groups = reserve.selection(
        exclusions(),
        commands(),
        64,
        (
            ("forum", forum, 768),
            ("articles", articles, 128),
            ("rust", rust, 36),
            ("dialogues", dialogues, 192),
            ("requests", requests, 512),
            ("sql", sql, 640),
        ),
    )
    reserve.save(FOLDER, SEED, groups, GROUPS)
    frozen = HERE / "balance_inputs.json"
    if frozen.exists():
        assert frozen.read_bytes() == (FOLDER / "manifest.json").read_bytes()
