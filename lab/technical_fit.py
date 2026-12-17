"""Ablate additional schema and title calibration on top of the SQL experiments."""

import argparse

import query_fit
from boundary_labels import OUT
from delta_fit import residual_fit
from language_fit import Calibration, dual, extend, spans
from technical_inputs import LAB, TRAIN

MIXED = Calibration(
    LAB / TRAIN,
    OUT / "technical",
    {
        "texts.jsonl": "9c43480bb6c791d97715e13a86bad8a68e89dbe6ff39620a7b126ffc58009082",
        "groups.json": "22511e83ed3e9f7691227bd828792f5d254613d8830c7806de58341e4c7157a3",
        "labels.tsv": "78e1d94268e20a6494cc9d41ef5c0a3e5fe70b13ef50641c65b609bad7442fad",
    },
    "technical",
)


def data():
    xy, masks = extend(*query_fit.data(), MIXED)
    assert len(xy[0]) == 844579
    return xy, masks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("spans", "fast", "balanced", "extra"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        if task == "spans":
            if args.check:
                raise ValueError("Verify calibration parameters after generating spans")
            spans(MIXED)
        elif task == "fast":
            dual(*data(), args.check, True, prefix="technical")
        elif task == "balanced":
            residual_fit(*data(), args.check, base="technical", prefix="technical")
        else:
            residual_fit(*data(), args.check, base="command", prefix="technical-only")
