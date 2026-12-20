"""A third sample for short inputs, with no labels and no model selection.

Use disjoint original IDs even where translations or other fields of a record
might look different. Treat all previously scored rows as development data.
"""

import json
import random

import pyarrow.parquet as pq
import replication_inputs as second
import reserve as first
from app_inputs import DATA
from build import HERE, OUT, digest
from piece_inputs import ASSISTANT, CLINC
from v2_holdout import checked

FOLDER = OUT / "short_inputs"
SEED = 372312
NAMES = ("commands", "clinc", "prompts", "mixed")


def previous(group, ids=False):
    meta = json.loads((HERE / "replication.json").read_bytes())["inputs"][group]
    path = second.FOLDER / (group + ("-ids" if ids else "") + ".json")
    assert digest(path) == meta["ids_sha256" if ids else "text_sha256"]
    return json.loads(path.read_bytes())


def used():
    for group in ("commands", "mixed", "documents", "rust"):
        yield from previous(group)
    yield from second.previously_used()


def commands():
    seen = {i for _, i in previous("commands", True)}
    for rows in second.commands():
        if rows[0][1] not in seen:
            yield rows


def mixed():
    def source(k):
        return k.split("_")[0] if "_" in k else "chat"

    seen = {(source(k), i) for k, i in previous("mixed", True)}
    for k, i, s in second.mixed():
        if (source(k), i) not in seen:
            yield k, i, s


def clinc():
    path = checked(DATA / "clinc.json", CLINC)
    rows = json.loads(path.read_bytes())["val"]
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    for j in order:
        yield "val", j, rows[j][0]


def prompts():
    # Discard full conversation trees from the piece, phrase and kana tests.
    path = checked(DATA / "oasst-more.parquet", ASSISTANT)
    table = pq.read_table(
        path,
        columns=["text", "role", "lang", "deleted", "review_result", "message_tree_id"],
    )
    assert len(table) == 84437
    rows = [
        r
        for r in table.to_pylist()
        if not r["deleted"] and r["review_result"] and r["text"]
    ]
    taken = {r["message_tree_id"] for r in random.Random(31337).sample(rows, 12000)}
    taken.update(
        r["message_tree_id"] for r in rows if r["lang"].startswith(("zh", "ja"))
    )
    random.Random(SEED + 1).shuffle(rows)
    for row in rows:
        tree = row["message_tree_id"]
        if (
            tree not in taken
            and row["role"] == "prompter"
            and len(row["text"].encode()) <= 128
        ):
            yield row["lang"], tree, row["text"]
            taken.add(tree)


def main():
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    groups = first.selection(
        used(),
        commands(),
        192,
        (("clinc", clinc, 2048), ("prompts", prompts, 384), ("mixed", mixed, 144)),
    )
    first.save(FOLDER, SEED, groups, NAMES)
    pin = HERE / "short_inputs.json"
    if pin.exists():
        assert pin.read_bytes() == (FOLDER / "manifest.json").read_bytes()


if __name__ == "__main__":
    main()
