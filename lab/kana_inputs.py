"""Reserve Japanese prompts, conversations and related reading questions."""

import json
import random
import tarfile

import han_inputs
import phrase_inputs as previous
from v2_benchmark import LAB

SUITE = "kana22"
SOURCE = LAB / SUITE
GROUPS = (
    "requests_ja",
    "requests_zh",
    "dialogs_ja",
    "reading_ja",
    "related_ja",
    "related_zh",
)
SEED = 651467


def exclude():
    yield from previous.exclude()
    with (previous.SOURCE / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)


def commands():
    from app_inputs import DATA, MASSIVE
    from v2_holdout import checked

    archive = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    ids = None
    languages = {"ja-JP": "requests_ja", "zh-CN": "requests_zh"}
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            lang = entry.name.removesuffix(".jsonl").split("/")[-1]
            if not entry.isfile() or lang not in languages:
                continue
            prompts = {
                r["id"]: r["utt"]
                for r in map(json.loads, tar.extractfile(entry))
                if r["partition"] == "dev"
            }
            assert prompts
            if ids is None:
                ids = sorted(prompts)
            assert sorted(prompts) == ids
            group = languages.pop(lang)
            for j, key in enumerate(ids):
                yield group, j, prompts[key]
    assert not languages


def questions():
    from app_inputs import DATA
    from v2_holdout import checked

    file = checked(DATA / "han/jsquad.json", han_inputs.SOURCES["jsquad.json"])
    for i, article in enumerate(json.loads(file.read_bytes())["data"]):
        for section in article["paragraphs"]:
            # The context and first question appeared in the reading study.
            for qa in section["qas"][1:]:
                yield "reading_ja", i, qa["question"]


def dialogs():
    import pyarrow.parquet as pq
    from app_inputs import DATA
    from piece_inputs import ASSISTANT
    from v2_holdout import checked

    file = checked(DATA / "oasst-more.parquet", ASSISTANT)
    rows = pq.read_table(
        file, columns=["text", "lang", "deleted", "review_result", "message_tree_id"]
    ).to_pylist()
    keep = [r for r in rows if not r["deleted"] and r["review_result"] and r["text"]]
    ids = {r["message_tree_id"] for r in random.Random(31337).sample(keep, 12000)}
    ids.update(r["message_tree_id"] for r in keep if r["lang"].startswith("zh"))
    groups = {}
    for row in keep:
        if row["message_tree_id"] in ids or not row["lang"].startswith("ja"):
            continue
        group = groups.setdefault(row["message_tree_id"], len(groups))
        yield "dialogs_ja", group, row["text"]


def related():
    import field_inputs
    import pyarrow.parquet as pq

    for lang in ("ja", "zh"):
        file = field_inputs.path(lang + ".parquet")
        table = pq.read_table(file, columns=["id", "sentence1", "sentence2"])
        assert len(table) == 2000
        for j, row in enumerate(table.to_pylist()):
            # The other member of each pair was used in the field study.
            yield "related_" + lang, row["id"], row["sentence" + str(2 - j % 2)]


def cases():
    rows = [
        (kind, k, s)
        for kind, k, s in (*commands(), *dialogs(), *questions(), *related())
        if len(s.encode()) <= 4096
    ]
    assert set(GROUPS) == {r[0] for r in rows}
    random.Random(SEED).shuffle(rows)
    yield from rows


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    build((SUITE,), (cases,), exclude)
