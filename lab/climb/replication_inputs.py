"""Independent repeat with disjoint IDs, extra languages and new collections."""

import json
import random
import zipfile

import document_inputs
import reserve as first
from app_inputs import DATA
from build import HERE, OUT, digest
from v2_holdout import checked

SEED = 9835671
FOLDER = OUT / "replication"
LOCALES = first.LOCALES + (
    "it-IT",
    "vi-VN",
    "th-TH",
    "pl-PL",
    "pt-PT",
    "nl-NL",
    "id-ID",
    "bn-BD",
    "he-IL",
    "fi-FI",
    "el-GR",
    "ta-IN",
)
CRATES = {
    "syn-3.0.10": "4ae9ccbea3a7b0b09443036490c8f34a8b1b760fd345e5c0dae0aac718faea79",
    "http-1.5.0": "918d3568bebf352712bc2ef3d46a8bcf1a75b373be6539de198e9105cbbf9ce0",
    "tracing-subscriber-0.3.23": "cb7f578e5945fb242538965c2d0b04418d38ec25c79d160cd279bf0731c8d319",
    "regex-automata-0.4.19": "41d60ef07df457506a0a1a2073112eb4aae5733dbd2813c3da77d1b0fd441158",
}
LONG = ("hotpotqa", "2wikimqa", "musique", "passage_retrieval_en", "triviaqa")


def previously_used():
    for key, meta in json.loads((HERE / "reserve.json").read_bytes())["inputs"].items():
        path = first.HOLDOUT / f"{key}.json"
        assert digest(path) == meta["text_sha256"]
        yield from json.loads(path.read_bytes())
    yield from first.old_texts()


def previous_ids(key):
    path = first.HOLDOUT / f"{key}-ids.json"
    assert (
        digest(path)
        == json.loads((HERE / "reserve.json").read_bytes())["inputs"][key]["ids_sha256"]
    )
    return json.loads(path.read_bytes())


def commands():
    seen = {k for _, k in previous_ids("commands")}
    for rows in first.commands(LOCALES):
        if rows[0][1] not in seen:
            yield rows


def mixed():
    def name(label):
        return label.split("_")[0] if "_" in label else "chat"

    seen = {(name(a), b) for a, b in previous_ids("mixed")}
    for a, b, s in first.mixed():
        if (name(a), b) not in seen:
            yield a, b, s


def documents():
    archive = checked(DATA / "contexts/longbench.zip", document_inputs.ARCHIVE)
    with zipfile.ZipFile(archive) as z:
        for j, name in enumerate(LONG):
            with z.open(f"data/{name}.jsonl") as stream:
                rows = list(map(json.loads, stream))
            random.Random(SEED + j).shuffle(rows)
            for r in rows:
                text = r["context"]
                if 4096 <= len(text.encode()) <= 65536:
                    yield name, r["_id"], text


def main():
    if not __debug__:
        raise RuntimeError("Use checks")
    groups = first.selection(
        previously_used(),
        commands(),
        144,
        (
            ("mixed", mixed, 192),
            ("documents", documents, 16),
            ("rust", lambda: first.code(CRATES), 40),
        ),
    )
    first.save(FOLDER, SEED, groups)
    pin = HERE / "replication.json"
    if pin.exists():
        assert pin.read_bytes() == (FOLDER / "manifest.json").read_bytes()


if __name__ == "__main__":
    main()
