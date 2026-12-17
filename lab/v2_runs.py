"""Measure repeated Unicode scalar costs. Store one bounded rate, no pieces."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess

import numpy as np
from profiles import PROFILES, ROOT
from reference import oracle
from v2_data import OUT, fragments, overlaps, protect

LENGTH = 48
RANGES = ((0x80, 0xD800), (0xE000, 0x10000), (0x1F000, 0x1FC00))


def runs():
    for a, b in RANGES:
        for code in range(a, b):
            yield chr(code) * LENGTH


def build():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    out = OUT / "runs"
    out.mkdir(exist_ok=True, parents=True)
    seen = set(protect())
    blocked = set(itertools.chain.from_iterable(map(fragments, seen)))
    with (OUT / "fit/texts.jsonl").open() as r:
        seen.update(map(json.loads, r))
    with (out / "texts.jsonl").open("w") as raw:
        for s in runs():
            if s in seen or overlaps(s, blocked):
                raise ValueError("Run already present in another split")
            print(json.dumps(s), file=raw)
    with (
        (out / "texts.jsonl").open("rb") as inp,
        (out / "labels.tsv").open("wb") as labels,
        (out / "methods.tsv").open("wb") as log,
    ):
        subprocess.run(
            oracle(),
            stdin=inp,
            stdout=labels,
            stderr=log,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
            check=True,
        )
    values = np.loadtxt(out / "labels.tsv", ndmin=2, dtype=np.int32)
    assert values.shape == (sum(b - a for a, b in RANGES), len(PROFILES))
    # The public count is bounded above by byte length, including when
    # the underlying tokenizer normalizes one scalar to a longer string.
    data = values.clip(0, 4 * LENGTH).astype("u1").T.tobytes()
    if args.check:
        if data != (ROOT / "src/v2/runs.bin").read_bytes():
            raise ValueError("Regenerated runs.bin differs")
    else:
        (OUT / "runs.bin").write_bytes(data)
    print("runs.bin", len(data), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    build()
