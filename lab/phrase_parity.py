"""Compare the direct and indexed Rust recurrences on all calibration keys."""

import json
import random
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import phrase_fit as fit
from energy import worker
from world_benchmark import light


def edge_cases(keys):
    # Include scalars that reset the recurrence and sequences that
    # straddle the byte cutoffs or force a late run split or rejection.
    for n in (6, 128, 512, 4096):
        for delta in (-1, 0, 1):
            size = n + delta
            yield ("一二三四" * ((size + 11) // 12))[: size // 3] + "." * (size % 3)
    rng = random.Random(0xAD194)
    punctuation = (
        "",
        "。",
        "…",
        "\x00",
        "\t",
        "㐀",
        "𠀀",
        "💡",
        "ゃ",
        "ｳ",
        "____",
        "漢" * 4,
    )
    for _ in range(8192):
        parts = [fit.unpack(rng.choice(keys)) for _ in range(rng.randint(2, 9))]
        parts.insert(rng.randrange(len(parts) + 1), rng.choice(punctuation))
        yield "".join(parts)


def compare(tmp):
    stream = (fit.DIR / "keys.bin").read_bytes()
    keys = [entry[0] for entry in struct.iter_unpack("<Q", stream)]
    assert len(keys) == json.loads(fit.PARAMETERS.read_bytes())["distinct"]
    # Bound each worker reply. This also exercises multiple cold loads.
    group = 200_000
    extras = list(edge_cases(keys))
    file = tmp / "keys.json"
    for start in range(0, len(keys), group):
        texts = [fit.unpack(k) for k in keys[start : start + group]]
        if start == 0:
            texts.extend(extras)
        file.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
        for i in fit.EXACT:
            with worker(fit.EXE, [file], light(i)) as (_, size, run):
                assert size == len(texts)
                direct = run("folded", 0)
                indexed = run("ending", 0)
                assert len(direct) == size and direct == indexed, (start, i)
    print(
        len(keys),
        "distinct keys and",
        len(extras),
        "extra cases agree across",
        len(fit.EXACT),
        "families",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    with TemporaryDirectory(dir=fit.DIR) as temp:
        compare(Path(temp))
