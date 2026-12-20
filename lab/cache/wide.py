"""Compare wider learned residuals with the same compact segment layout."""

import argparse

import numpy as np
from accuracy import metrics
from cache_lab import LAB, csv_out
from probe import build, call, job, panel
from thermal import DEV

KEYS = ("p16+d19", "p16+d20", "p16+d21", "p16+z21", "p16+d22")
IDS = (0, 8, 11)


def assess():
    rows = []
    files, _ = panel(DEV)
    for i in IDS:
        data = np.load(LAB / f"validation/{i}.npz")
        jobs = [
            job("ranked" if k == "p16+d20" else "wide", "3:" + k, i, 19, 128)
            for k in KEYS
        ]
        for k, z in zip(KEYS, call(files, jobs), strict=True):
            if k == "p16+d20":
                np.testing.assert_array_equal(z, data["compact"])
            vals = []
            for j, (_, g) in enumerate(DEV):
                a, b = data["slices"][j : j + 2]
                m = metrics(data["y"][a:b], z[a:b])
                rows.append(dict(profile=i, spec=k, group=g, **m))
                vals.append(round(m["wape"], 2))
            print(i, k, vals)
    csv_out("wide.csv", rows, LAB)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "assess"))
    if ap.parse_args().op == "build":
        build(["4:p16+d20", *["3:" + k for k in KEYS]])
    else:
        assess()
