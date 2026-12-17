"""Prepare disjoint calibration commands and repeated formatting."""

import json
import random
import tarfile
import unicodedata

from app_inputs import DATA, LAB, MASSIVE
from piece_inputs import TEST as REQUESTS
from piece_inputs import exclude as older
from v2_holdout import build, checked

TRAIN = "commands10"
STRESS = "challenge10"


def protected():
    yield from older()
    with (LAB / REQUESTS / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def both_forms():
    for s in protected():
        yield s
        if not s.isascii() and not unicodedata.is_normalized("NFC", s):
            yield unicodedata.normalize("NFC", s)


def utterances(partition, count):
    """Sample the same source IDs across all translations in one split."""
    assert partition in ("train", "dev")
    path = checked(DATA / "amazon-massive-dataset-1.0.tar.gz", MASSIVE)
    ids = None
    locales = set()
    with tarfile.open(path, mode="r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith(".jsonl"):
                continue
            assert entry.name.startswith("1.0/data/")
            locale = entry.name[9:-6]
            assert locale not in locales
            locales.add(locale)
            examples = {}
            for row in map(json.loads, archive.extractfile(entry)):
                if row["partition"] == partition:
                    assert row["locale"] == locale
                    examples[row["id"]] = row["utt"]
            if ids is None:
                ids = random.Random("command-source-" + partition).sample(
                    sorted(examples), count
                )
            for key in ids:
                yield locale, examples[key]
    assert len(locales) == 51


def layout(training):
    # Give isolated runs and alternating groups of symbols real neighbors.
    rng = random.Random(9416 if training else 3810)
    spacers = [
        " ",
        "\t",
        "\n",
        "\r\n",
        "\u00a0",
        "\u2002",
        "\u2003",
        "\u2007",
        "\u2009",
        "\u200b",
        "\u202f",
        "\u2060",
        "\u3000",
        "\ufeff",
    ]
    marks = list("-_+=*.#:~|/\x60") + [chr(c) for c in range(0x2500, 0x25A0)]
    for j in range(5200 if training else 720):
        alphabet = spacers if j % 2 else marks
        block = rng.choice(alphabet)
        widths = (
            (5, 8, 12, 16, 24, 32, 41) if training else (6, 11, 15, 28, 49, 80, 123)
        )
        n = rng.choice(widths)
        if j % 4 == 0:
            unit = block * rng.randint(1, 6) + rng.choice(alphabet) * rng.randint(1, 7)
            chunk = (unit * (1 + n // len(unit)))[:n]
        else:
            chunk = block * n
        if training:
            text = f"{j:04} {rng.choice(['id', 'test', 'key'])}{chunk}{j % 47}"
        else:
            text = f"[[{j}]]{chunk}end\n{chunk}."
        yield "spacer" if j % 2 else "graphic", text


def train():
    for locale, s in utterances("train", 1536):
        yield "utterance", locale, s
    for tag, s in layout(True):
        yield "utterance", tag, s


def stress():
    for locale, s in utterances("dev", 480):
        yield "command", locale, s
    for tag, s in layout(False):
        yield tag, "mixed", s


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build((TRAIN, STRESS), (train, stress), both_forms)
