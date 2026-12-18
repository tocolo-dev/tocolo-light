"""Pin the separate command, question and sentence inputs and check 19 reference tokenizers before evaluation."""

import argparse
import json

from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import verify
from lexicon_inputs import GROUPS, SOURCE
from machine_pins import FILES
from profiles import ROOT

DIR = OUT / "lexicon"
PINS = ROOT / "lab/lexicon_inputs.json"


def pinned():
    return json.loads(PINS.read_bytes())


def select(group):
    assert group in GROUPS
    return [k == group for _, k, _ in json.loads((SOURCE / "groups.json").read_bytes())]


def references():
    verify(SOURCE, pinned(), DIR)
    checks = json.loads((DIR / "counts.json").read_bytes())["checks"]
    assert len(checks) == 19 and not any(row["differences"] for row in checks.values())
    texts = json.loads((DIR / "inputs.json").read_bytes())
    for g in GROUPS:
        values = [s for s, ok in zip(texts, select(g), strict=True) if ok]
        sizes = [len(v.encode()) for v in values]
        assert 0 < min(sizes) and max(sizes) <= 4096
        put(DIR / f"{g}.json", json.dumps(values, ensure_ascii=False).encode())
        print(g, len(sizes), sum(sizes), "bytes", max(sizes), "largest", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("pins", "references"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "pins":
            export(PINS, {k: digest(SOURCE / k) for k in FILES}, args.check)
        else:
            references()
