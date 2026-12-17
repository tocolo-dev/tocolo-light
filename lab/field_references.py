"""Verify the final programming, SQL and translation panel independently."""

from boundary_labels import OUT
from language_benchmark import verify
from v2_benchmark import LAB

SOURCE = LAB / "field14"
DIR = OUT / "field"
PINNED = {
    "texts.jsonl": "df330b03cdd6fe01c84c49c92977b5ef57124ad14620517c6c9f7ad62a88924e",
    "groups.json": "e8186509a60b087378aab6f826f2a73d875941c23785e38be0d2ad9c992137d0",
    "labels.tsv": "2e6415c6f7a227769baf36db281ff9faca431975d712677f684ddb81e6a06f33",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    verify(SOURCE, PINNED, DIR)
