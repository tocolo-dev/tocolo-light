"""Calibration on the training split of WiLI, before testing full paragraphs."""

import argparse

import stride_fit
from boundary_labels import OUT
from language_fit import Calibration, augmented, dual, extend, spans
from v2_fit import LAB

DATA = OUT / "world"
WIKI = Calibration(
    LAB / "wiki7",
    DATA,
    {
        "texts.jsonl": "ed1041576b361ae2809025eaf5a5a2465df08df38dbf2eeef80c9fdf2ccb255a",
        "groups.json": "ca83741e4932168f5407b1cb757a788f7868a069e9076863f321e3ff6f490870",
        "labels.tsv": "be9416e7ec74cd29a24a8645c55dc24d01ca2dd7606f344469c1a0a54f7c33bb",
    },
    "wiki",
)


def calibration():
    return extend(*augmented(), WIKI)


def train(name, check):
    if name == "spans":
        if check:
            raise ValueError("Check fitted tables after generating the training masks")
        spans(WIKI)
        return
    data, masks = calibration()
    if name == "stride":
        stride_fit.train(check, data=data, source=masks, name="world-stride")
    else:
        dual(data, masks, check, name == "corrected", prefix="world")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("spans", "direct", "corrected", "stride")
    )
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in opts.tasks:
        train(task, opts.check)
