"""Seeded pure-number and mixed controls for the numeric routing investigation."""

import json
import random
import string

from boundary_count import EXACT
from boundary_labels import OUT
from energy import put
from field_references import SOURCE
from language_benchmark import pack
from panel_references import reference

FAMILIES = EXACT
DIR = OUT / "numbers"
# Probe odd alignments, each sample boundary and longer digit runs.
SIZES = (
    1,
    2,
    3,
    4,
    7,
    13,
    20,
    35,
    64,
    111,
    197,
    379,
    511,
    800,
    1023,
    2047,
    2048,
    2049,
    4095,
    4096,
    4097,
    8192,
)


def cases():
    rng = random.Random(371320)
    for n in SIZES:
        for digit in string.digits:
            yield "uniform", digit * n
        if n < 4:
            continue
        for _ in range(8):
            yield "random", "".join(rng.choices(string.digits, k=n))
            yield "binary", "".join(rng.choices("01", k=n))
            yield (
                "zeros",
                ("0" * (n // 3)) + "".join(rng.choices(string.digits, k=n - n // 3)),
            )
            cycle = str(rng.randrange(10000, 10000000))
            yield "cycle", (cycle * n)[:n]
            start = rng.randint(100, 999)
            yield (
                "sequence",
                "".join(str(x) for x in range(start, start + n // 3 + 1))[:n],
            )
            # All three pieces are mixed when concatenated, even if a piece
            # alone would take the numeric shortcut.
            split = rng.randint(1, n - 1)
            digits = "".join(rng.choices(string.digits, k=n))
            yield (
                "mixed",
                digits[:split]
                + rng.choice((" ", ":", ";", "💰", "."))
                + digits[split:],
            )


def samples():
    seen = set()
    items = []
    for kind, text in cases():
        if text in seen or (kind not in ("uniform", "mixed") and len(set(text)) == 1):
            continue
        seen.add(text)
        items.append((kind, text))
    return items


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    data = [text for _, text in samples()]
    DIR.mkdir(exist_ok=True)
    put(DIR / "inputs.json", json.dumps(data, ensure_ascii=False).encode())
    methods = (SOURCE / "methods.tsv").read_text().splitlines()
    for i in FAMILIES:
        engine, count = reference(i, methods[i].split("\t")[-1])
        counts = [count(t) for t in data]
        put(DIR / f"truth-{i}.bin", pack(counts))
        print(i, len(data), engine, sum(counts), flush=True)
        del count
