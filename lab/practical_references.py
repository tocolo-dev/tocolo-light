"""Generate raw reference counts independently of the saved Tocolo labels."""

from boundary_labels import OUT
from language_benchmark import verify
from v2_benchmark import LAB

SOURCE = LAB / "practical12"
DIR = OUT / "practical"
PINNED = {
    "texts.jsonl": "5e6442e299fb997a8aed1d1ecc29f748ed68414f370f915020ea56e014b842e3",
    "groups.json": "d029ddce17c6f6e30c5cee72a2e657db279a18996d2e2e553189db632f6d27a4",
    "labels.tsv": "d8ffc49fd9000f8600cef455e1c9579e2c3e62d1dbba69030eb04d923526a513",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    verify(SOURCE, PINNED, DIR)
