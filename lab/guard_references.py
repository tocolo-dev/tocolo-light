"""Verify the exact short-input references before testing any guard."""

import argparse
import json

from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from guard_inputs import SOURCE
from language_benchmark import verify
from machine_pins import FILES
from profiles import ROOT

DIR = OUT / "guard"
PINS = ROOT / "lab/guard_inputs.json"
GROUPS = ("sentences", "separators")


def pinned():
    return json.loads(PINS.read_bytes())


def tags():
    return [k for _, k, _ in json.loads((SOURCE / "groups.json").read_bytes())]


def select(group):
    assert group in GROUPS
    return [("_" in name) == (group == "separators") for name in tags()]


def references():
    verify(SOURCE, pinned(), DIR)
    checks = json.loads((DIR / "counts.json").read_bytes())["checks"]
    assert len(checks) == 19
    assert not any(row["differences"] for row in checks.values())
    texts = json.loads((DIR / "inputs.json").read_bytes())
    for g in GROUPS:
        rows = [s for s, use in zip(texts, select(g), strict=True) if use]
        # No sampling on these short texts. Check each count directly.
        sizes = [len(s.encode()) for s in rows]
        assert min(sizes) > 0 and max(sizes) <= 2048
        put(DIR / (g + ".json"), json.dumps(rows, ensure_ascii=False).encode())
        print(g, len(rows), "bytes", sum(sizes), "largest", max(sizes))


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
