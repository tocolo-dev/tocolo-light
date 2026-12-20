"""Sixth, unlabeled draw for the follow-up speed experiment."""

import json

import pyarrow.parquet as pq
import reserve as first
from build import digest
from cache_lab import HERE, LAB
from fresh import GROUPS as FIFTH
from fresh import exclusions, input_file

DEST = LAB / "transfer"
SEED = 10972831
GROUPS = ("chat", "mixed", "code", "dialogues")
CRATES = {
    "hyper-1.11.1": "27b501faa50e7a26c3d3560ca625132f4078a17771f4810baf70475ae48cbe43",
    "quinn-proto-0.11.18": "a9746dbde176634f4f2f1faf2404e30a31b2bc1e9cafb5329c95d8177a18c9fc",
    "rustls-0.23.46": "48e13bd8c0e9365c43cfa5c9e8f9ad49d3c8444926c9aac819e0e4dc503c8fdf",
    "tower-0.5.3": "ebe5ef63511595f1344e2d5cfa636d973292adc0eec1f0ad45fae9f0851ab1d4",
    "mio-1.2.3": "4b18443e9c262bfe8fa82f51666e2642c53393f7e5c27b3e1aeab922cff5b9d8",
}


def seen():
    yield from exclusions()
    for g in FIFTH:
        yield from json.loads(input_file(g).read_bytes())


def chat(begin, end):
    table = pq.read_table(
        first.transfer_inputs.file("ultrachat.parquet"), columns=["messages"]
    )
    # Earlier draws used only the first 2,400 remaining UltraChat IDs.
    ids = first.unused(len(table), 861388, 3512, 1800)[begin:end]
    assert begin >= 2400 and len(ids) == end - begin
    for i, row in zip(ids, table.take(ids).to_pylist(), strict=True):
        yield i, row["messages"]


def requests():
    for i, turns in chat(2400, 6400):
        text = turns[0]["content"]
        n = len(text.encode())
        if n <= 1024:
            yield ("short" if n <= 128 else "medium"), i, text


def mixed():
    for n, (i, turns) in enumerate(chat(6400, 8200)):
        if n % 3 == 2:
            yield (
                "dialogue",
                i,
                json.dumps(turns, ensure_ascii=False, separators=(",", ":")),
            )
        else:
            yield ("user", "reply")[n % 3], i, turns[n % 3]["content"]
    sql = json.loads(first.field_inputs.path("sql.json").read_bytes())
    for n, i in enumerate(first.unused(len(sql), 1532, 6400, 1024)[3000:6000]):
        name = ("answer", "question", "context")[n % 3]
        yield "sql_" + name, i, sql[i][name]
    with first.field_inputs.path("corpus.jsonl").open() as stream:
        forum = list(map(json.loads, stream))
    for n, i in enumerate(first.unused(len(forum), 47264, 5000, 1024)[1800:3600]):
        name = ("title", "text")[n % 2]
        yield "forum_" + name, i, forum[i][name]


def longer():
    for i, turns in chat(8200, 10000):
        text = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
        if 4096 < len(text.encode()) <= 131072:
            yield "dialogue", i, text


def path(g):
    file = DEST / f"{g}.json"
    spec = json.loads((HERE / "transfer.json").read_bytes())["inputs"][g]
    assert digest(file) == spec["text_sha256"]
    assert digest(DEST / f"{g}-ids.json") == spec["ids_sha256"]
    return file


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    groups = first.selection(
        seen(),
        (),
        0,
        (
            ("chat", requests, 768),
            ("mixed", mixed, 160),
            ("code", lambda: first.code(CRATES), 36),
            ("dialogues", longer, 144),
        ),
    )
    first.save(DEST, SEED, groups, GROUPS)
    if (HERE / "transfer.json").exists():
        assert (HERE / "transfer.json").read_bytes() == (
            DEST / "manifest.json"
        ).read_bytes()
