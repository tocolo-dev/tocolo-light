"""Reserve matching command IDs across three scripts plus two related panels."""

import json
import random
import tarfile

import han_inputs
import kana_inputs as previous
from v2_benchmark import LAB

SUITE = "lexicon23"
SOURCE = LAB / SUITE
GROUPS = (
    "directives_ja",
    "directives_zh",
    "directives_ko",
    "related_ko",
    "additional_zh",
)
SEED = 618243


def exclude():
    yield from previous.exclude()
    with (previous.SOURCE / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)


def chosen(keys):
    # Use the original source IDs, even when a training string was dropped.
    keys = sorted(keys)
    used = set(random.Random("command-source-train").sample(keys, 1536))
    return random.Random(SEED).sample(sorted(set(keys) - used), 4096)


def commands():
    from app_inputs import DATA, MASSIVE
    from v2_holdout import checked

    archive = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    ids = None
    languages = {
        "ja-JP": "directives_ja",
        "zh-CN": "directives_zh",
        "ko-KR": "directives_ko",
    }
    with tarfile.open(archive, mode="r|gz") as tar:
        for entry in tar:
            lang = entry.name.removesuffix(".jsonl").split("/")[-1]
            if not entry.isfile() or lang not in languages:
                continue
            prompts = {
                r["id"]: r["utt"]
                for r in map(json.loads, tar.extractfile(entry))
                if r["partition"] == "train"
            }
            if ids is None:
                ids = chosen(prompts)
            assert chosen(prompts) == ids
            group = languages.pop(lang)
            for j, key in enumerate(ids):
                yield group, j, prompts[key]
    assert not languages


def questions():
    from app_inputs import DATA
    from v2_holdout import checked

    source = checked(DATA / "han/cmrc.json", han_inputs.SOURCES["cmrc.json"])
    for i, article in enumerate(json.loads(source.read_bytes())["data"]):
        for section in article["paragraphs"]:
            for qa in section["qas"][1:]:
                yield "additional_zh", i, qa["question"]


def related():
    import field_inputs
    import pyarrow.parquet as pq

    table = pq.read_table(
        field_inputs.path("ko.parquet"), columns=["id", "sentence1", "sentence2"]
    )
    assert len(table) == 2000
    for j, row in enumerate(table.to_pylist()):
        yield "related_ko", row["id"], row["sentence" + str(2 - j % 2)]


def cases():
    rows = [
        (kind, k, s)
        for kind, k, s in (*commands(), *questions(), *related())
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
