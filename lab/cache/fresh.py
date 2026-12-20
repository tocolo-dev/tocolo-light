"""Unlabeled fifth draw for cold-start work. Never import this code from a fit."""

import json
import random

import context_inputs as fourth
import pyarrow.parquet as pq
import reserve as first
import short_inputs as third
from build import digest
from cache_lab import HERE, LAB, OUT
from piece_inputs import ASSISTANT
from v2_holdout import checked

FRESH = LAB / "fresh"
SEED = 18891447
GROUPS = ("commands", "clinc", "prompts", "mixed", "medium", "rust", "long")
PRIOR = HERE.parent / "climb"
CRATES = {
    "chrono-0.4.45": "1aa79e62e7697b8e29b513a68abacf485adcd1fe8284a4316c5ae868e6633327",
    "rayon-1.12.0": "fb39b166781f92d482534ef4b4b1b2568f42613b53e5b6c160e24cfbfa30926d",
    "h2-0.4.19": "ef8e5e5a340588f4452631496976cf8636d4a7ecf600239fdc27615d2530bc16",
    "icu_normalizer-2.4.0": "404a3b8c486f205c87fe7f23ab6894d84a4ad76d6e4671ae1981ba7def87c599",
    "tokio-util-0.7.19": "494815d09bf52b5548659851081238f0ca39ff638363907596da739561c62c52",
}


def previous(name):
    group = "context_inputs" if name == "contexts" else "short_inputs"
    data = json.loads((PRIOR / (group + ".json")).read_bytes())["inputs"][name]
    path = OUT / group / (name + "-ids.json")
    assert digest(path) == data["ids_sha256"]
    return json.loads(path.read_bytes())


def exclusions():
    yield from fourth.exclusions()
    path = fourth.FOLDER / "contexts.json"
    meta = json.loads((PRIOR / "context_inputs.json").read_bytes())["inputs"][
        "contexts"
    ]
    assert digest(path) == meta["text_sha256"]
    yield from json.loads(path.read_bytes())


def commands():
    seen = {i for _, i in previous("commands")}
    for rows in third.commands():
        if rows[0][1] not in seen:
            yield rows


def unused(name, source):
    def key(k, i):
        if name == "mixed":
            return (k.split("_")[0] if "_" in k else "chat", i)
        return i

    seen = {key(k, i) for k, i in previous(name)}
    for k, i, s in source():
        marker = key(k, i)
        if marker not in seen:
            yield k, i, s
            seen.add(marker)


def medium():
    path = checked(third.DATA / "oasst-more.parquet", ASSISTANT)
    data = pq.read_table(
        path,
        columns=["text", "role", "lang", "deleted", "review_result", "message_tree_id"],
    )
    assert len(data) == 84437
    rows = [
        r
        for r in data.to_pylist()
        if not r["deleted"] and r["review_result"] and r["text"]
    ]
    # Exclude even unused trees that could have gone into the short prompt panel.
    taken = {tree for _, tree, _ in third.prompts()}
    taken.update(r["message_tree_id"] for r in random.Random(31337).sample(rows, 12000))
    taken.update(
        r["message_tree_id"] for r in rows if r["lang"].startswith(("zh", "ja"))
    )
    random.Random(SEED).shuffle(rows)
    for row in rows:
        tree = row["message_tree_id"]
        if (
            tree not in taken
            and row["role"] == "prompter"
            and 128 < len(row["text"].encode()) <= 1024
        ):
            yield row["lang"], tree, row["text"]
            taken.add(tree)


def main():
    if not __debug__:
        raise RuntimeError("Use checks")
    groups = first.selection(
        exclusions(),
        commands(),
        192,
        (
            ("clinc", lambda: unused("clinc", third.clinc), 1024),
            ("prompts", lambda: unused("prompts", third.prompts), 512),
            ("mixed", lambda: unused("mixed", third.mixed), 160),
            ("medium", medium, 384),
            ("rust", lambda: first.code(CRATES), 32),
            ("long", lambda: unused("contexts", fourth.contexts), 12),
        ),
    )
    assert not (
        {i for _, i, _ in groups["prompts"]} & {i for _, i, _ in groups["medium"]}
    )
    first.save(FRESH, SEED, groups, GROUPS)
    if (HERE / "fresh.json").exists():
        assert (HERE / "fresh.json").read_bytes() == (
            FRESH / "manifest.json"
        ).read_bytes()


def input_file(group, ids=False):
    meta = json.loads((HERE / "fresh.json").read_bytes())["inputs"][group]
    path = FRESH / (group + ("-ids" if ids else "") + ".json")
    assert digest(path) == meta["ids_sha256" if ids else "text_sha256"]
    return path


if __name__ == "__main__":
    main()
