"""Check only the independent raw-text counts on the application holdout."""

from four_benchmark import DIR
from language_benchmark import verify
from v2_benchmark import LAB

SOURCE = LAB / "applications8"
PINNED = {
    "texts.jsonl": "d8be74519ed65edfb9d7697e0d05ab2b0909a7644c770005361e2392e1810880",
    "groups.json": "65003f3faa7013209171758fe0c72310331cca173c23ca5996fd6c53d4911431",
    "labels.tsv": "8e082a05256791290daffcc99f039439c87e0a577c517d376138d101b31afd94",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    verify(SOURCE, PINNED, DIR)
