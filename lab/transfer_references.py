"""Verify an independent multi-source test and two earlier long-context groups."""

import argparse
import json

from boundary_labels import OUT
from energy import digest, put
from language_benchmark import verify
from panel_benchmark import paths
from panel_references import reference
from v2_benchmark import LAB
from world_benchmark import REPRESENTATIVE

SOURCE = LAB / "transfer11"
DIR = OUT / "transfer"
PINNED = {
    "texts.jsonl": "c11eb4f19652adf743bebebc296520aa3115b199af383dc42b08bcb089c10c1f",
    "groups.json": "3246a3d5fd8c47e7c5353993635c552fe9cf04912dbb77ea1d2472a706de69ab",
    "labels.tsv": "a8096ddca192aea124a3f8c8ff03a03eed512a078ac87dfc38d366e1eeb7b6f3",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}


def long_inputs():
    import tiktoken
    import tokenizers

    routes = (SOURCE / "methods.tsv").read_text().splitlines()
    assert digest(SOURCE / "methods.tsv") == PINNED["methods.tsv"]
    for group in ("8192", "128000"):
        rows = [s for p in paths(group) for s in json.loads(p.read_bytes())]
        out = {
            "files": {p.name: digest(p) for p in paths(group)},
            "tiktoken": tiktoken.__version__,
            "tokenizers": tokenizers.__version__,
            "counts": {},
        }
        for i in REPRESENTATIVE:
            kind, count = reference(i, routes[i].split("\t")[-1])
            out["counts"][str(i)] = [count(s) for s in rows]
            print(group, i, kind, len(rows), flush=True)
        put(DIR / f"truth-{group}.json", json.dumps(out).encode())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--long", action="store_true")
    if cli.parse_args().long:
        long_inputs()
    else:
        verify(SOURCE, PINNED, DIR)
