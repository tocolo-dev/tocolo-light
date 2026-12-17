"""Reserve disjoint Chinese sentences and controlled formatting probes."""

import json
import random

import policy_inputs as prior
from v2_benchmark import LAB

SUITE = "separators20"
SOURCE = LAB / SUITE
SEED = 950239
SEPARATORS = {
    "dash": "-",
    "space": " ",
    "equals": "=",
    "mixed": "- \t_",
    "letter": "a",
    "digit": "7",
    "stop": "。",
    "han": "一",
}
LENGTHS = (4, 8, 16, 32, 64)


def exclude():
    yield from prior.exclude()
    with (prior.SOURCE / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)


def cases():
    import pyarrow.parquet as pq
    import transfer_inputs

    table = pq.read_table(transfer_inputs.file("xnli.parquet"))
    assert len(table) == 5010
    blocked = set(random.Random(116544).sample(range(len(table)), 1024))
    blocked.update(prior.unused(len(table), 116544, 1024, 256))
    rows = [i for i in range(len(table)) if i not in blocked]
    assert len(rows) == 3730
    rng = random.Random(SEED)
    rng.shuffle(rows)
    probes = [(k, n) for k in SEPARATORS for n in LENGTHS] * 60
    rng.shuffle(probes)
    cases = []
    for j, (i, row) in enumerate(zip(rows, table.take(rows).to_pylist(), strict=True)):
        text = row["premise"]["zh"]
        if j < len(probes):
            name, n = probes[j]
            mark = (SEPARATORS[name] * n)[:n]
            mid = len(text) // 2
            cases.append((f"{name}_{n}", i, text[:mid] + mark + text[mid:]))
        else:
            h = row["hypothesis"]
            cases.append(("premise", i, text))
            cases.append(("hypothesis", i, h["translation"][h["language"].index("zh")]))
    rng.shuffle(cases)
    yield from cases


if __name__ == "__main__":
    from v2_holdout import build

    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    build((SUITE,), (cases,), exclude)
