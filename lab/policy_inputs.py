"""Fresh, disjoint inputs for checking a preselected pair of Rust policies."""

import json
import random

import han_inputs
from v2_benchmark import LAB

SUITE = "policy19"
SOURCE = LAB / SUITE
SOURCE_HASHES = {
    "drcd.json": "e236df03861ba241bd7b29628cd48b3b8e339c60137e041a4358b5320ed61928",
    "conversation.jsonl": "421fbf602154bcfcd55f943edf636ef8734183ffec68f4580de178b7ec3b5a25",
    "story.jsonl": "4232edf09a2d852c3fe405fc95092eeceff79ec1aef43c85404a86cbde91b811",
    "news.jsonl": "f7ac3f49d1f58c8c24b63d80e866ba1d9a37af3423afc13904182778b02b48ee",
    "tables.jsonl": "277667b5bd9942607bd0144e401f41299fed7a930f78298f14ccb33acffb96a3",
}
LONG = ("conversation", "story", "news", "tables")
SEED = 706441


def exclude():
    yield from han_inputs.exclude()
    with (LAB / han_inputs.SUITE / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def unused(total, old_seed, old_count, new_count):
    # Drop the entire set of previously drawn rows, including those whose
    # text was subsequently rejected by the duplicate filter.
    taken = set(random.Random(old_seed).sample(range(total), old_count))
    remaining = [i for i in range(total) if i not in taken]
    return random.Random(SEED + old_seed).sample(remaining, new_count)


def cases():
    import field_inputs
    import pyarrow.parquet as pq
    import transfer_inputs
    from app_inputs import DATA
    from v2_holdout import checked

    def source(name):
        return checked(DATA / "routes" / name, SOURCE_HASHES[name])

    rows = []
    articles = json.loads(source("drcd.json").read_bytes())["data"]
    for i, article in enumerate(articles):
        for para in article["paragraphs"]:
            rows.append(("drcd_context", i, para["context"]))
            rows.append(("drcd_question", i, para["qas"][0]["question"]))
    for n, name in enumerate(LONG):
        with source(name + ".jsonl").open() as stream:
            records = list(map(json.loads, stream))
        for j in random.Random(SEED + n).sample(range(len(records)), 128):
            rows.append((name, j, records[j]["context"]))

    xnli = pq.read_table(transfer_inputs.file("xnli.parquet"))
    assert len(xnli) == 5010
    selected = unused(len(xnli), 116544, 1024, 256)
    for j, row in zip(selected, xnli.take(selected).to_pylist(), strict=True):
        for language, text in row["premise"].items():
            rows.append(("xnli_" + language, j, text))

    dialog = pq.read_table(
        transfer_inputs.file("ultrachat.parquet"), columns=["messages"]
    )
    assert len(dialog) == 23110
    selected = unused(len(dialog), 861388, 3512, 1800)
    for n, (j, row) in enumerate(
        zip(selected, dialog.take(selected).to_pylist(), strict=True)
    ):
        turns = row["messages"]
        if n < 1500:
            assert turns[0]["role"] == "user" and turns[1]["role"] == "assistant"
            rows.append(("prompt", j, turns[0]["content"]))
            rows.append(("reply", j, turns[1]["content"]))
        else:
            rows.append(
                (
                    "dialogue",
                    j,
                    json.dumps(turns, ensure_ascii=False, separators=(",", ":")),
                )
            )

    sql = json.loads(field_inputs.path("sql.json").read_bytes())
    assert len(sql) == 78577
    for j in unused(len(sql), 1532, 6400, 1024):
        for k in ("question", "context", "answer"):
            rows.append(("sql_" + k, j, sql[j][k]))
    with field_inputs.path("corpus.jsonl").open() as stream:
        forum = list(map(json.loads, stream))
    assert len(forum) == 32176
    for j in unused(len(forum), 47264, 5000, 1024):
        for k in ("title", "text"):
            rows.append(("programming_" + k, j, forum[j][k]))
    random.Random(SEED - 1).shuffle(rows)
    yield from rows


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    build((SUITE,), (cases,), exclude)
