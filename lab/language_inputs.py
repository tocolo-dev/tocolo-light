"""Prepare added calibration sentences and a disjoint 204-column stress test."""

import bz2
import json
import random

import pyarrow.parquet as pq
from panel_inputs import FILES
from panel_inputs import exclude as earlier
from panel_references import NAMES
from v2_benchmark import LAB, MIXED, SIZES, inputs
from v2_holdout import build, checked

LANGS = FILES / "languages"
PINNED = {
    "ben": "622ffa129dc936f5f4a1f77e7959da7c4626f7cfd0c7f99f31436e8ff8b7a890",
    "fin": "94324e38e9b9c767ec4fdb30f59e1a989344e3f5700789b3706c8523aebd1aef",
    "flores": "37adade6f0174c18b1169721196ae22d6294157c46d9d77f4b2152afa0d5d2b5",
    "heb": "1032ebfa945c6efaff7df653f73f363677d772c6c442ba3fe8fd018610eada34",
    "ind": "08b2cccbee6359eebd3f851e11fb66a082416a56de2149aa0817f7d9e64b0a28",
    "mar": "a58535f036d5a62cd9af4afa496e7f63da85612a05624553f930c572e0a8fb1a",
    "nld": "1bb44fa3b45e7cb18d7e40d054e1e8ca879ed3a8ae87aa1d542c5aa73d9186fc",
    "pes": "139432707e5e9d3741d8c308f117c215d16a4fa666516f6c5740096cbf110fb2",
    "pol": "387cc4cb47a2f59ccd9be89c7f9d06d9f65b10cd59a7871dad2ede06574bca05",
    "por": "19bb5ae862ccdbd1fd66120792b6c9d63caa691f95555390a88cb9ef02417aba",
    "swe": "30265381e74f3c834fd8584307490513661cc17bdc98a352ac25967b4681a288",
    "swh": "8477c25b2bb9fcbc3a12798e00b0131a5b4e1e746da70862194144a72dfed16a",
    "tam": "7e806956dac93743e195790b5bceb864bb5390c5fdfbefb8e0257a06d9141e92",
    "tel": "7cfa1953b97586dd163421501a2a506b8cf620ccc0644d8ebc2608f5b689cd9f",
    "ukr": "6e340c692bda1e8ce28fc90b8cc21378c8f2642bcaf170e43257786404b5c15b",
}
AUGMENT = "sentences6"
EVAL = "flores6"


def previous():
    yield from earlier()
    for name in NAMES:
        with (LAB / name / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)
    for file in inputs(MIXED + tuple(f"t{n}" for n in SIZES)):
        yield from json.loads(file.read_bytes())


def calibration():
    for lang, sha in PINNED.items():
        if lang == "flores":
            continue
        src = checked(LANGS / f"{lang}.tsv.bz2", sha)
        with bz2.open(src, "rt", encoding="utf-8") as f:
            sentences = [row.rstrip("\n").split("\t", 2)[2] for row in f]
        rng = random.Random("broaden-" + lang)
        rng.shuffle(sentences)
        for s in sentences[:6000]:
            if 8 <= len(s) <= 360:
                yield "sentence", lang, s


def evaluation():
    table = pq.read_table(checked(LANGS / "flores.parquet", PINNED["flores"]))
    assert table.shape == (1012, 204)
    # Use the same row order in every translation. Reserve the final 212
    # sentences solely for longer concatenations, so no text appears twice.
    order = list(range(len(table)))
    random.Random(51849).shuffle(order)
    for key in table.column_names:
        column = table[key].to_pylist()
        for i in order[:800]:
            yield "single", key, column[i]
        for j in range(800, len(order), 8):
            yield "joined", key, " ".join(column[i] for i in order[j : j + 8])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((AUGMENT, EVAL), (calibration, evaluation), previous)
