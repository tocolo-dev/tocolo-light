"""Add multilingual Wikipedia calibration and a sealed paragraph test."""

import io
import json
import zipfile
from collections import Counter

from language_inputs import AUGMENT, EVAL, FILES, LAB, previous
from v2_holdout import build, checked

ARCHIVE = FILES / "universal/wili-2018.zip"
SHA256 = "727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f"
CAL = "wiki7"
TEST = "paragraphs7"


def exclude():
    yield from previous()
    for name in (AUGMENT, EVAL):
        with (LAB / name / "texts.jsonl").open() as stream:
            yield from map(json.loads, stream)


def rows(train):
    part = "train" if train else "test"
    counts = Counter()
    with (
        zipfile.ZipFile(checked(ARCHIVE, SHA256)) as archive,
        io.TextIOWrapper(archive.open(f"x_{part}.txt"), encoding="utf-8") as texts,
        io.TextIOWrapper(archive.open(f"y_{part}.txt"), encoding="utf-8") as codes,
    ):
        for text, code in zip(texts, codes, strict=True):
            text = text.removesuffix("\n")
            code = code.strip()
            counts[code] += 1
            if train:
                # Bound sparse solver memory. Only a partial final UTF-8
                # character can be discarded because decoding above is strict.
                text = text.encode()[:240].decode("utf-8", "ignore")
            yield "wiki" if train else "paragraph", code, text
    assert len(counts) == 235 and set(counts.values()) == {500}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((CAL, TEST), (lambda: rows(True), lambda: rows(False)), exclude)
