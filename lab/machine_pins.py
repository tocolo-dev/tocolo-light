"""Hashes for two disjoint sets. Only calibration files enter the fitter."""

import argparse
import json

from boundary_report import export
from energy import digest
from profiles import ROOT
from v2_benchmark import LAB

SOURCE = LAB / "machine16"
TEST = LAB / "confirm16"
INDEX = ROOT / "lab/machine_inputs.json"
FILES = ("texts.jsonl", "labels.tsv", "groups.json", "methods.tsv", "excluded.json")


def pinned(folder):
    return json.loads(INDEX.read_bytes())[folder.name]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    items = {d.name: {k: digest(d / k) for k in FILES} for d in (SOURCE, TEST)}
    export(INDEX, items, cli.parse_args().check)
