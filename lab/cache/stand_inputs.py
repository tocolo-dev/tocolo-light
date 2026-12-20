"""Seventh unlabeled draw. Separate short requests from sustained text."""

import json
import random
import zipfile

import reserve
import transfer
from build import digest
from cache_lab import HERE, LAB
from v2_data import S
from v2_holdout import MLQA, checked

SEED = 8158093
FOLDER = LAB / "independent"
LARGE = ("chunks", "passages", "code", "dialogues")
GROUPS = ("questions", "requests", *LARGE)
LANGUAGES = ("ar", "de", "en", "es", "hi", "vi", "zh")
CRATES = {
    "bitvec-1.1.1": "ddcec3d12c579d40898fe0a9a358a803c23e9c52ca3c425707f81c9436211837",
    "indexmap-2.15.0": "79f7d9f3c5adb32b20c91a75e49ba642d67cf8a0c3df7432e685f2bfefa14b78",
    "reqwest-0.13.5": "16a1cfa75cc186dd73d5818e510e042e40927bccc9c236b061cea97e1eb08029",
    "nom-8.0.0": "df9761775871bdef83bee530e60050f7e54b1105350d6884eb0fb4f46c2f9405",
    "aho-corasick-1.1.5": "c982642fa9e8606056828ee9a8505737230110bb1099153c79efe865c59d12ba",
    "brotli-decompressor-5.0.3": "3a32acac15fe1967bc3986b2a6347dffc965602354ea6f450ad07e8bfd253583",
}


def seen():
    yield from transfer.seen()
    for group in transfer.GROUPS:
        yield from json.loads(transfer.path(group).read_bytes())


def parallel():
    # Remove whole paragraph draws, including question IDs appearing in other
    # languages, from the three earlier studies of this archive's test split.
    used, pool = set(), []
    with zipfile.ZipFile(checked(S / "MLQA_V1.zip", MLQA)) as archive:
        for lang in LANGUAGES:
            name = f"MLQA_V1/test/test-context-{lang}-question-{lang}.json"
            data = json.loads(archive.read(name))["data"]
            rows = [p for a in data for p in a["paragraphs"] if p["qas"]]
            for key, n in (
                ("v2-mlqa-", 640),
                ("boundary-holdout-", 550),
                ("stride-test-", 640),
            ):
                idx = set(random.Random(key + lang).sample(range(len(rows)), n))
                used.update(q["id"] for j in idx for q in rows[j]["qas"])
                rows = [p for j, p in enumerate(rows) if j not in idx]
            pool.extend((lang, p) for p in rows)
    random.Random(SEED).shuffle(pool)
    short, passages = [], []
    for lang, p in pool:
        ids = {q["id"] for q in p["qas"]}
        if not ids.isdisjoint(used):
            continue
        question = p["qas"][0]["question"]
        if 512 < len(p["context"].encode()) <= 4096:
            passages.append((lang, min(ids), p["context"]))
        elif len(question.encode()) <= 128:
            short.append((lang, min(ids), question))
        else:
            continue
        used.update(ids)
    return short, passages


def users():
    for i, turns in transfer.chat(10000, 11600):
        text = turns[0]["content"]
        if 128 < len(text.encode()) <= 512:
            yield "user", i, text


def chunks():
    for i, turns in transfer.chat(11600, 13100):
        text = turns[1]["content"]
        if 512 < len(text.encode()) <= 4096:
            yield "reply", i, text
    with reserve.field_inputs.path("corpus.jsonl").open() as stream:
        forum = list(map(json.loads, stream))
    for i in reserve.unused(len(forum), 47264, 5000, 1024)[3600:9000]:
        text = forum[i]["text"]
        if 512 < len(text.encode()) <= 4096:
            yield "forum", i, text


def longer():
    for i, turns in transfer.chat(13100, 14000):
        text = json.dumps(turns, ensure_ascii=False, separators=(",", ":"))
        if 4096 < len(text.encode()) <= 131072:
            yield "dialogue", i, text


def code():
    for package, file, text in reserve.code(CRATES):
        if len(text.encode()) > 512:
            yield package, file, text


def path(group, ids=False):
    meta = json.loads((HERE / "stand_inputs.json").read_bytes())["inputs"][group]
    p = FOLDER / (group + ("-ids" if ids else "") + ".json")
    assert digest(p) == meta["ids_sha256" if ids else "text_sha256"]
    return p


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    short, passages = parallel()
    groups = reserve.selection(
        seen(),
        (),
        0,
        (
            ("questions", lambda: short, 96),
            ("requests", users, 512),
            ("chunks", chunks, 384),
            ("passages", lambda: passages, 128),
            ("code", code, 50),
            ("dialogues", longer, 192),
        ),
    )
    reserve.save(FOLDER, SEED, groups, GROUPS)
    frozen = HERE / "stand_inputs.json"
    if frozen.exists():
        assert frozen.read_bytes() == (FOLDER / "manifest.json").read_bytes()
