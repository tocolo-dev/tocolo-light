"""Separate Chinese and Japanese reading tests for the Han-character experiment."""

import json
import random
import zipfile

import document_inputs
from document_references import SOURCE as DOCUMENTS

SUITE = "read18"
SOURCES = {
    "cmrc.json": "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
    "jsquad.json": "fb0a57a35281ff03bbe7f0e878cff5b577985fbe6fcb242e7e8ddb63d1c0ab11",
    "reading.json": "357d0d8d2a29bc845cbe50e048c263629f5e527b70f24c3e0838c387c8d3cb54",
    "dialogue.json": "8c7054930a40aeb288ad7c51c42fa93d54aef678ccab29c75d46a7432f4f6278",
}
LONG = ("multifieldqa_zh", "dureader", "vcsum", "lsht", "passage_retrieval_zh")


def exclude():
    yield from document_inputs.exclude()
    with (DOCUMENTS / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def cases():
    from app_inputs import DATA
    from v2_holdout import checked

    def records(name):
        filename = name + ".json"
        path = checked(DATA / "han" / filename, SOURCES[filename])
        return json.loads(path.read_bytes())

    rows = []
    for name in ("cmrc", "jsquad"):
        for i, article in enumerate(records(name)["data"]):
            for paragraph in article["paragraphs"]:
                rows.append((name + "_context", i, paragraph["context"]))
                rows.append((name + "_question", i, paragraph["qas"][0]["question"]))
    for name in ("reading", "dialogue"):
        for i, (turns, _, _) in enumerate(records(name)):
            assert turns and all(isinstance(s, str) for s in turns)
            rows.append(("c3_" + name, i, "\n".join(turns)))
    archive = checked(DATA / "contexts/longbench.zip", document_inputs.ARCHIVE)
    with zipfile.ZipFile(archive) as z:
        for name in LONG:
            with z.open(f"data/{name}.jsonl") as f:
                for i, record in enumerate(map(json.loads, f)):
                    rows.append(("long_" + name, i, record["context"]))
    random.Random(514077).shuffle(rows)
    yield from rows


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((SUITE,), (cases,), exclude)
