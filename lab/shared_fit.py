"""Compare one common correction with smaller independent correction tables."""

import argparse

import numpy as np
from boundary_fit import MODELS, Model, fit, model_data, pack_trigrams, write
from boundary_labels import OUT
from boundary_profiles import EXACT, mask_loader
from profiles import PROFILES


def common():
    # Every exact family gets one vote. Only calibration-fitted tables
    # contribute, including the count-only fit without usable spans.
    total = np.zeros(1 << 20, dtype=np.int32)
    for i in EXACT:
        path = OUT / f"corrected8-{PROFILES[i][0]}.bin"
        rates = np.fromfile(path, dtype="i1", offset=1 << 24)
        if rates.shape != total.shape:
            raise ValueError(f"Unexpected table size for {path}")
        total += rates
    return np.rint(total / len(EXACT)).astype("i1")


def train(check):
    texts, truth, weights = model_data()
    shared = common()
    write("shared", "context", shared.tobytes(), check)
    masks = mask_loader()
    for name, config, fixed in (
        ("shared", MODELS["direct"], shared),
        ("small16", Model(2, 16, both=True, triple=True), None),
        ("small18", Model(2, 18, both=True, triple=True), None),
    ):
        tables = fit(
            config,
            texts,
            truth[:, EXACT].copy(),
            weights,
            EXACT,
            masks,
            shared=fixed,
        )
        for i, table in zip(EXACT, tables, strict=True):
            write(name, PROFILES[i][0], pack_trigrams(table), check)
        del tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    train(cli.parse_args().check)
