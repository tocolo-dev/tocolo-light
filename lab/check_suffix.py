"""Probe sampling and switching edges with generated valid UTF-8, including NUL."""

import json
import random
import tempfile
from pathlib import Path

import numpy as np
import suffix_benchmark as suite
from energy import worker
from profiles import PROFILES

equal = np.testing.assert_array_equal
SEEDS = (
    "\0a",
    "1",
    "12123",
    "é漢字",
    "😉😀︎😇",
    "中文語漢abc",
    "\r\t\n\\{}",
    "─" * 9 + "1",
)


def cases():
    sizes = {0, 1, 2, 3}
    for edge in (8, 16, 32, 64, 128, 512, 1024, 2048, 4096, 8192, 32768, 131072):
        sizes.update(range(edge - 7, edge + 8))
    rng = random.Random(1918)
    for n in sorted(sizes):
        for part in SEEDS:
            b = part.encode()
            text = (b * (n // len(b) + 1))[:n].decode("utf8", "ignore")
            yield text + "!" * (n - len(text.encode()))
        yield "".join(chr(rng.randint(0, 127)) for _ in range(n))


def check(i, file, lengths):
    route = suite.light(i)
    with worker(str(suite.EXE), [file], route) as (_, size, call):
        assert size == len(lengths) and call("verify", 0)
        p = {key: np.asarray(call(key, 0)) for key in suite.OPS}
        for values in p.values():
            assert np.all(values <= lengths)
            equal(values == 0, lengths == 0)
        for w in (2, 3, 4):
            flat = p[f"suffix{w}"]
            equal(flat, p[f"adjacent{w}"])
            equal(flat, p[f"packed{w}"])
            if w >= 3:
                equal(
                    p[f"switch{w}"], np.where(lengths <= 128, p["next_balanced"], flat)
                )
    with worker(str(suite.EXE), ["--latency", file], route) as (_, size, call):
        assert size == len(lengths)
        for key, reference in p.items():
            counts, ns = np.asarray(call(key, 17101070168453063454)).T
            equal(counts, reference)
            assert (ns >= 0).all()
    print(PROFILES[i][0], size, "edge cases verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    rows = list(cases())
    sizes = np.array([len(t.encode()) for t in rows])
    with tempfile.TemporaryDirectory(dir=suite.DIR) as dest:
        path = Path(dest) / "edges.json"
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
        for i in suite.REPRESENTATIVE:
            check(i, path, sizes)
