"""Verify the WiLI test split with independent encoders without running Light."""

from boundary_labels import OUT
from language_benchmark import verify
from v2_benchmark import LAB

DIR = OUT / "world"
SOURCE = LAB / "paragraphs7"
PINNED = {
    "texts.jsonl": "526883a178f4b0b4aec43ad54d1eca5e0ce50e7e6769803b6e108022c88d07b8",
    "groups.json": "c2fef7fddbe76c76fa985b93c9a635fa19c63815c94b393640a19fe8c35b8bcf",
    "labels.tsv": "aed75440b9d319b2449fc374e1d9d20abd3f89f72b89e4fd7c3bee17e31af730",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    verify(SOURCE, PINNED, DIR)
