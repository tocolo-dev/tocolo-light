"""Assemble one profile's compact pack from the training-only scores."""

import argparse
import hashlib
import json

from build import digest, put
from cache_lab import HERE, LAB
from labels import EXACT, PROFILES

DEST = LAB / "packs"
SCORES = LAB / "scores/ranked"
MAGIC = b"TLC2"


def table(i):
    b = (SCORES / f"p16+d20-{i}.bin").read_bytes()
    assert len(b) == (1 << 16) + (1 << 20)
    # The development worker keeps corrections biased by 128. The public
    # counter instead reinterprets the very same deltas as two's-complement i8.
    base = b[: 1 << 16]
    signed = b[1 << 16 :].translate(bytes(i ^ 128 for i in range(256)))
    words = (LAB / f"tags/dict-{i}-3.bin").read_bytes()
    assert len(words) == 1 << 20
    return MAGIC + bytes([i, 0, 0, 0]) + base + signed + words


def assemble(check):
    expected = json.loads((HERE / "compact_packs.json").read_bytes())
    checks = {}
    for i in EXACT:
        name = PROFILES[i][0]
        file = DEST / (name + ".tlc")
        payload = table(i)
        assert len(payload) == 2162696
        assert hashlib.sha256(payload).hexdigest() == expected[name], name
        if check:
            assert file.read_bytes() == payload
        else:
            put(file, payload)
        checks[name] = digest(file)
        print(name, checks[name], flush=True)
    assert checks == expected


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Use checks")
    assemble(ap.parse_args().check)
