"""Reserve short Chinese text and Japanese controls for an independent follow-up."""

import json
import random
import tarfile

import guard_inputs
import han_inputs
from v2_benchmark import LAB

SUITE = "phrases21"
SOURCE = LAB / SUITE
GROUPS = ("commands_zh", "commands_ja", "questions", "assistance")
SEED = 8272661


def exclude():
    yield from guard_inputs.exclude()
    with (guard_inputs.SOURCE / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def commands():
    from app_inputs import DATA, MASSIVE
    from v2_holdout import checked

    # Skip both sets of test items used in app_inputs and piece_inputs.
    # Training and dev partitions of MASSIVE are excluded in full.
    path = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    ids = None
    locales = {"zh-CN": "commands_zh", "ja-JP": "commands_ja"}
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            locale = member.name.removesuffix(".jsonl").split("/")[-1]
            if not member.isfile() or locale not in locales:
                continue
            source = {
                row["id"]: row["utt"]
                for row in map(json.loads, archive.extractfile(member))
                if row["partition"] == "test"
            }
            blocked = set(random.Random(291188).sample(sorted(source), 512))
            remaining = sorted(set(source) - blocked)
            blocked.update(random.Random(459317).sample(remaining, 512))
            keep = sorted(set(source) - blocked)
            if ids is None:
                ids = keep
            assert ids == keep
            group = locales.pop(locale)
            for j, key in enumerate(ids):
                yield group, j, source[key]
    assert not locales


def assistance():
    import pyarrow.parquet as pq
    from app_inputs import DATA
    from piece_inputs import ASSISTANT
    from v2_holdout import checked

    path = checked(DATA / "oasst-more.parquet", ASSISTANT)
    rows = pq.read_table(
        path,
        columns=["text", "role", "lang", "deleted", "review_result", "message_tree_id"],
    ).to_pylist()
    keep = [r for r in rows if not r["deleted"] and r["review_result"] and r["text"]]
    # Hold out complete conversation trees from the earlier 12,000 rows.
    taken = {row["message_tree_id"] for row in random.Random(31337).sample(keep, 12000)}
    groups = {}
    for r in keep:
        if r["message_tree_id"] in taken or not r["lang"].startswith("zh"):
            continue
        group = groups.setdefault(r["message_tree_id"], len(groups))
        yield "assistance", group, r["text"]


def questions():
    from app_inputs import DATA
    from v2_holdout import checked

    # The associated reading passages or dialogs were validation texts.
    # This related subset has different fields and is reported separately.
    base = 0
    for name in ("reading.json", "dialogue.json"):
        file = checked(DATA / "han" / name, han_inputs.SOURCES[name])
        rows = json.loads(file.read_bytes())
        for j, (_, items, _) in enumerate(rows):
            for q in items:
                yield "questions", base + j, q["question"]
        base += len(rows)


def cases():
    rows = [
        (k, g, s)
        for k, g, s in (*commands(), *assistance(), *questions())
        if len(s.encode()) <= 4096
    ]
    assert set(GROUPS) == {k for k, _, _ in rows}
    random.Random(SEED).shuffle(rows)
    yield from rows


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    build((SUITE,), (cases,), exclude)
