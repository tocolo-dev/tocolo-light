"""Separate sources for the assessment after the technical calibration round."""

import json
import random

import pyarrow.parquet as pq
from app_inputs import DATA
from technical_inputs import LAB, TRAIN
from technical_inputs import exclude as protected
from v2_holdout import build, checked

TEST = "field14"
HASHES = {
    "sql.json": "280961458ccb74731104ae9af715797a0332327a33a210120a6884085a5c03f0",
    "corpus.jsonl": "8ccab1a30048df7a873dcd1d41ee441f44cbbad430d427fc148051fe3836abd7",
    "de.parquet": "9f50249f813edbde93aa86668775779671457aee6b0fa334d1acd5d8d9f83fe6",
    "en.parquet": "fdb1e43f1068cf0cec955327cfdedc2d3065f15d3cd673c9d0002e6e87cc7915",
    "es.parquet": "5ba872e113a79c783616e59d3d28ec0e922b6db745d797e5eb95010a32928bee",
    "fr.parquet": "98844ef252bf38c42cbbf144ec30984c9e54c4c204d0e777c083831130593f4b",
    "ja.parquet": "a75eb349a59de7c0db1c408c4db29f8d9fbbc75cbd57d637f8a2454ae89abfd8",
    "ko.parquet": "b27692abb0b1be9f9a3a22f80cee749d9dd35870a6f2874c594777aac3aa6988",
    "zh.parquet": "cdae3237c12a49165aacf489d3ab60b832b7672e7775abf937a1495f3ab75c80",
}


def path(key):
    return checked(DATA / "final" / key, HASHES[key])


def exclude():
    yield from protected()
    with (LAB / TRAIN / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)


def cases():
    # Separate fields for interpretation, row identifiers for resampling.
    with path("corpus.jsonl").open() as stream:
        forum = list(map(json.loads, stream))
    assert len(forum) == 32176
    for j in random.Random(47264).sample(range(len(forum)), 5000):
        for key in ("title", "text"):
            yield "programming_" + key, j, forum[j][key]
    sql = json.loads(path("sql.json").read_bytes())
    assert len(sql) == 78577
    for j in random.Random(1532).sample(range(len(sql)), 6400):
        for key in ("question", "context", "answer"):
            yield "sql_" + key, j, sql[j][key]
    # Take one side per source row. Keep the same choice across translations.
    source = None
    columns = ["id", "sentence1", "sentence2"]
    for lang in ("de", "en", "es", "fr", "ja", "ko", "zh"):
        table = pq.read_table(path(lang + ".parquet"), columns=columns)
        assert len(table) == 2000
        ids = table["id"].to_pylist()
        if source is None:
            source = ids
        assert source == ids and len(set(ids)) == 2000
        for j, row in enumerate(table.to_pylist()):
            yield "pairs_" + lang, row["id"], row[columns[1 + j % 2]]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TEST,), (cases,), exclude)
