"""Independently verify raw counts on held-out commands and layout cases."""

from boundary_labels import OUT
from language_benchmark import verify
from v2_benchmark import LAB

SOURCE = LAB / "challenge10"
PINNED = {
    "texts.jsonl": "e5ec972d4f0a245f09ccb06f7cca2ea5064beccbe3f5af0e6f2e5962542e94dd",
    "groups.json": "a1f8c903002136631a932a45a129d9af5fc9a0c6337b9cd36303d3f48c733a91",
    "labels.tsv": "add208f7c8687903528233a88edd014cd43a83884e1a0bb7caa7e201ed177e09",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    verify(SOURCE, PINNED, OUT / "commands")
