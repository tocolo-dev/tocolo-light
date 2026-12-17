"""Add generated query syntax to the existing corpus without changing the scoring code."""

import argparse

import piece_fit
from boundary_labels import OUT
from command_fit import calibration
from command_pieces import expand
from delta_fit import residual_fit
from language_fit import Calibration, dual, extend, spans
from query_inputs import LAB, TRAIN

QUERIES = Calibration(
    LAB / TRAIN,
    OUT / "queries",
    {
        "texts.jsonl": "ec2c3b2118627ef6e63cfd115dc70ca4abe46296b0af40202298991da460094d",
        "groups.json": "1b4e774b09fa0e65f8b9dae8a81c4d45de5f77800b81136bce6ea9d4474b49a3",
        "labels.tsv": "95b5f93c489a7c59e63f993c59686d85865da06c0fa9e67222b0a615b8d227bd",
    },
    "query",
)


def data():
    xy, masks = extend(*calibration(), QUERIES)
    assert len(xy[0]) == 809090
    return xy, masks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("spans", "fast", "balanced", "extra", "pieces")
    )
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in opts.tasks:
        if task == "spans":
            if opts.check:
                raise ValueError("Check the weights after generating source masks")
            spans(QUERIES)
        elif task == "fast":
            dual(*data(), opts.check, True, prefix="query")
        elif task == "balanced":
            residual_fit(*data(), opts.check, base="query", prefix="query")
        elif task == "pieces":
            piece_fit.build(opts.check, dest=QUERIES.output, source=data, expand=expand)
        else:
            # Alternate with frozen Fast. Only rerun the six-byte regression.
            residual_fit(*data(), opts.check, base="command", prefix="query-only")
