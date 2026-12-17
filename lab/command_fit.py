"""Train the command variants only on upstream training data and synthetic layout."""

import argparse

from boundary_labels import OUT
from language_fit import Calibration, dual, extend, spans
from v2_fit import LAB
from world_fit import calibration as base

DATA = OUT / "commands"
COMMANDS = Calibration(
    LAB / "commands10",
    DATA,
    {
        "texts.jsonl": "8f6083b21deda21180cf68c4d769ca3ce12ebb4fb7d322f47f69a6d1a4bbe304",
        "groups.json": "fe1e289f14f93adf8e97823ce6ce7d592ed70b423fad1b0f7182bd53e1bed20e",
        "labels.tsv": "883b46b80c1f6633d1a57aa404791e67f57b33db5c2818bfd2d4a0f5ccee94e5",
    },
    "utterance",
)


def calibration():
    return extend(*base(), COMMANDS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("spans", "direct", "corrected"))
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in opts.tasks:
        if task == "spans":
            if opts.check:
                raise ValueError("Check the weights after generating source masks")
            spans(COMMANDS)
        else:
            dual(*calibration(), opts.check, task == "corrected", prefix="command")
