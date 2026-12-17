"""Freeze and verify a fresh test of short requests and programs."""

from language_benchmark import verify
from piece_benchmark import DIR
from v2_benchmark import LAB

SOURCE = LAB / "requests9"
PINNED = {
    "texts.jsonl": "22960cc0b72f1cadeadeb3a76a24cc40c86089f2f5e0a92d634908f4f2c34690",
    "groups.json": "cbb7d516431d76bfd1f215ba3c9fcb7c37ca511759ab26d846818aac204c06e6",
    "labels.tsv": "860859ec4601ea917c17132aac7ba9fc352945d3dc75c1aa3c1474c106504e14",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    verify(SOURCE, PINNED, DIR)
