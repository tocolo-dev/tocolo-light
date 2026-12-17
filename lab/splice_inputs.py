"""Recombine previously evaluated text to check fragment joins and reuse."""

import json
import random

from boundary_labels import OUT
from energy import put
from language_benchmark import check_inputs, pack
from panel_references import reference
from profiles import PROFILES
from transfer_references import PINNED, SOURCE
from world_benchmark import REPRESENTATIVE

DIR = OUT / "splice"
# Left bytes, inserted bytes, right bytes, number of different keys.
CASES = {
    "snippets": ((3, 21), (8, 48), (4, 31), 4096),
    "passages": ((512, 960), (12, 96), (640, 1152), 1024),
    "documents": ((4192, 7496), (16, 120), (4160, 7488), 256),
}
SIZE = 64


def outer_parts(prefix, suffix, i):
    return prefix[i % SIZE], suffix[(i * 13 + i // SIZE * 17) % SIZE]


def assembled(pieces):
    prefix, inputs, suffix = pieces
    for j, s in enumerate(inputs):
        a, b = outer_parts(prefix, suffix, j)
        yield a + s + b


def examples():
    check_inputs(SOURCE, PINNED)
    with (SOURCE / "texts.jsonl").open() as stream:
        texts = list(map(json.loads, stream))
    groups = json.loads((SOURCE / "groups.json").read_bytes())
    rows = list(zip(texts, groups, strict=True))
    pool = [v for v, g in rows if g[1] in ("reply", "answer", "schema", "history")]
    rng = random.Random(378042)

    def fragment(width):
        n = rng.randint(*width)
        raw = bytearray()
        while len(raw) < n:
            raw += rng.choice(pool).encode() + b"\n"
        # Only the last, potentially partial UTF-8 scalar may be removed.
        return raw[:n].decode("utf8", errors="ignore")

    for name, (left, span, right, count) in CASES.items():
        if name == "snippets":
            # Include boundaries with no separating whitespace.
            prefix = [f'{{"field{j}":"' for j in range(SIZE)]
            suffix = [f'","n":{j}}}' for j in range(SIZE)]
            items = [v for v, g in rows if g[1] in ("premise", "hypothesis", "prompt")]
            # Short source prefixes cut on Unicode scalar boundaries.
            inputs = [
                v.encode()[: rng.randint(*span)].decode("utf8", errors="ignore")
                for v in rng.sample(items, count)
            ]
        else:
            prefix = [fragment(left) + "\nQuestion: " for _ in range(SIZE)]
            suffix = ["\nContext: " + fragment(right) for _ in range(SIZE)]
            items = [
                v
                for v, g in rows
                if g[1] in ("premise", "hypothesis", "prompt")
                and span[0] <= len(v.encode()) <= span[1]
            ]
            inputs = rng.sample(items, count)
        parts = [prefix, inputs, suffix]
        assert all(inputs) and len(list(assembled(parts))) == count
        assert max(len(s.encode()) for s in assembled(parts)) <= 16384
        yield name, parts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    groups = dict(examples())
    for name, data in groups.items():
        put(DIR / (name + ".json"), json.dumps(data, ensure_ascii=False).encode())
    methods = (SOURCE / "methods.tsv").read_text().splitlines()
    for i in REPRESENTATIVE:
        route = methods[i].split("\t")[-1]
        engine, count = reference(i, route)
        for name, parts in groups.items():
            result = [count(s) for s in assembled(parts)]
            put(DIR / f"truth-{name}-{i}.bin", pack(result))
            print(name, PROFILES[i][0], engine, len(result), sum(result), flush=True)
        del count
