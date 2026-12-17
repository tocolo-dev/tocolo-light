"""Verify all syntax and title labels with independent reference tokenizers."""

from boundary_labels import OUT
from language_benchmark import verify
from v2_benchmark import LAB

SOURCE = LAB / "syntax13"
DIR = OUT / "syntax"
PINNED = {
    "texts.jsonl": "d0f8c08af3b2f2e7ecbec5163f993f397abf2fe4062ddb361da44ea228c16970",
    "groups.json": "00a5e7bc2475b32cd44f1094da1f227eed87fccc6321fd6e9a8a700abf6c0530",
    "labels.tsv": "6d573e9c3706f9defe4b7a96a25bf906df33bad1d7bed0e03b28be31eccca714",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    verify(SOURCE, PINNED, DIR)
