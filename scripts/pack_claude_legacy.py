"""Pack ctok 1.4.0's witnessed v3 vocabulary for the native Rust reader."""

import argparse
import hashlib
import json
import struct
import subprocess
from itertools import takewhile
from pathlib import Path

from ctok.engine import build_vocab
from ctok.notation import parse_marked

DIGEST = "ecc7d2a2ebc5049c9a225a2972012fa78627c460c773a8a2266bbe764a7ad621"


def varint(n):
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return out


def pack(source):
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Unexpected ctok pieces_v3.json revision")
    data = json.loads(source)
    groups = data["tokens"]
    parsed = [
        parse_marked(piece)
        for group, entries in groups.items()
        if group != "bytes_fallback"
        for piece in entries
    ]
    # Rust represents the five boundary glyphs U+FDD0..U+FDD4 as C0 bytes.
    alphabet = str.maketrans({0xFDD0 + i: i + 1 for i in range(5)})
    pieces = sorted(p.translate(alphabet).encode() for p in build_vocab(parsed, groups))
    prefixes = sorted(bytes.fromhex(key) for key in groups["bytes_fallback"])
    meta = data["meta"]
    blob = bytearray(
        struct.pack(
            "<4sBBBBHI",
            b"CTOK",
            2,
            meta["fold_quotes"],
            meta["message_overhead"],
            meta["allcaps_min"],
            len(prefixes),
            len(pieces),
        )
    )
    for prefix in prefixes:
        blob.append(len(prefix))
        blob.extend(prefix)
    previous = b""
    for piece in pieces:
        shared = sum(
            1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, piece))
        )
        suffix = piece[shared:]
        blob.extend(varint(shared))
        blob.extend(varint(len(suffix)))
        blob.extend(suffix)
        previous = piece
    return blob


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    packed = subprocess.check_output(
        ["zstd", "-q", "-19", "-c"], input=pack(args.source.read_bytes())
    )
    args.output.write_bytes(packed)


if __name__ == "__main__":
    main()
