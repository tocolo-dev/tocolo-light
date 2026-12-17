"""Build raw inputs for the cross-family study. Never load predictions here."""

import json
import random

import pyarrow.parquet as pq
from boundary_labels import RESERVED
from profiles import ROOT
from stride_inputs import exclude as earlier
from v2_data import OUT
from v2_holdout import build, checked, code

FILES = ROOT / "target/experiments/panels"
TYDI = "38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d"
DIALOGUE = "6de36eca7e7b9b10975fd5ea3f47391df172d8b3c15d03d84d763cbaab015fda"
MATH = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
PROJECTS = {
    "serde_json-1.0.157.crate": "debc07d7854b58dfc9e9b75c1ed833dbc8fa7e5a1458fc0c7e33d217567eb9cc",
    "tokio-1.54.1.crate": "b52fd3255258d26fac7264ab5a76b53c13367136dc011d3d6ad4f8ed070396a3",
    "regex-1.13.2.crate": "9807af0e638c12e753aa1b4e601791bf2a8f71274023c8bbeec12fc149950857",
    "unicode-segmentation-1.14.0.crate": "8d309bcbf7a8c8c9b320728bfe9b8c49c0f177e26fd5bff47528db4cb7df8ddc",
}


def multilingual():
    path = checked(FILES / "tydi-validation.parquet", TYDI)
    table = pq.read_table(path, columns=["id", "question", "context"])
    for row in table.to_pylist():
        language = row["id"].split("-")[0]
        yield "question", language, row["question"]
        yield "passage", language, row["context"]


def conversations():
    with checked(FILES / "dialogsum.test.jsonl", DIALOGUE).open() as stream:
        for row in map(json.loads, stream):
            yield "conversation", "english", row["dialogue"]
            yield "summary", "english", row["summary1"]


def arithmetic():
    with checked(FILES / "gsm8k-test.jsonl", MATH).open() as stream:
        for row in map(json.loads, stream):
            yield "math question", "english", row["question"]
            yield "worked answer", "english", row["answer"]


def libraries():
    for key, digest in PROJECTS.items():
        rows = list(code({key: digest}, 19933))
        random.Random(key).shuffle(rows)
        for package, language, text in rows[:480]:
            yield language, package, text


def exclude():
    yield from earlier()
    for name in RESERVED:
        with (OUT / name / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)


if __name__ == "__main__":
    build(
        ("tydi5", "dialogue5", "math5", "rust5"),
        (multilingual, conversations, arithmetic, libraries),
        exclude,
    )
