"""Screen precomputed paired estimates of omitted second lookups."""

import argparse

import numpy as np
import residual_fit as fit
import residuals

# A corrected pair uses selected + gain * delta. Other positions use skipped.
# "shared" keeps one pair table by compensating only the expected average.
RULES = {
    "shared_2_1": (2, 1, True),
    "shared_2_15": (2, 1.5, True),
    "shared_4_2": (4, 2, True),
    "shared_4_3": (4, 3, True),
    "single": (1, 0, True),
    "two_1": (2, 1, False),
    "two_15": (2, 1.5, False),
    "two_2": (2, 2, False),
    "four_2": (4, 2, False),
    "four_3": (4, 3, False),
    "four_4": (4, 4, False),
    "eight_6": (8, 6, False),
    "eight_8": (8, 8, False),
}


def tables(base, mean, rule):
    step, gain, shared = rule

    def adjust(scale):
        return (base + np.rint(scale * mean)).clip(-64, 191).astype("i2")

    if shared:
        pair = adjust(1 - gain / step)
        return pair, pair
    return adjust(1), adjust(1 - gain)


def units(i, geometry, *, updates):
    x, idx, starts = geometry
    base, extra = fit.scores(i)
    p = x & 65535
    delta = extra[(x * np.uint32(0x9E3779B9)) >> 16].astype("i2")

    def totals(score):
        if updates:
            score[starts] *= -1
        return np.add.reduceat(score, starts, dtype="i8")

    # A complete group of four pair addresses fits in one 64-bit load.
    # Only the last correction would need additional bytes. Quantize the
    # 4/3 multiplier into the signed table before the scan.
    inflated = np.rint(delta * 4 / 3).clip(-128, 127).astype("i2")
    yield "three", totals(4 * (base[p] + np.where((idx & 3) != 3, inflated, 0)))

    for name in ("mean", "groups"):
        mean = fit.read(name, i)
        for label, rule in RULES.items():
            step, gain, _ = rule
            skipped, selected = tables(base, mean, rule)
            even = (idx & (step - 1)) == 0
            values = 4 * skipped[p]
            retain = 4 * selected[p] + int(gain * 4) * delta
            result = np.where(even, retain, values)
            yield name + "_" + label, totals(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    residuals.main(p.parse_args().jobs, units, "residual_fit.csv")
