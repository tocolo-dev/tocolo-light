"""Probe an optional ASCII-only, no-segmentation path with much smaller tables."""

import argparse

import numpy as np
from accuracy import metrics
from cache_lab import LAB, csv_out
from labels import group_counts
from probe import build, call, job, panel
from thermal import DEV, FOLDER

SPECS = (
    "g15",
    "u14+v14",
    "u14+h15",
    "u14+d16",
    "u14+h16",
    "u14+d17",
    "g15+d16",
    "u14+r15+d16",
    "u14+v14+h16",
    "u14+v14+d16",
    "u14+v14+d17",
    "u14+h15+d16",
    "u14+h16+d17",
    "u14+v14+r15+d16",
    "u14+v14+h16+d17",
    "u14+v14+d18",
    "u14+v14+d20",
)
SHORT = (32, 48, 64, 128)


def screen(folder, ids, specs):
    # Directions only, never infer a result on untested non-ASCII text.
    dev = DEV[:6]
    paths, texts = panel(dev)
    ascii_bytes = np.array([len(s) if s.isascii() else 9999 for s in texts])
    rows = []
    for i in ids:
        truth = [group_counts(tag, i, g)["y"] for tag, g in dev]
        edges = np.cumsum([0, *map(len, truth)])
        main = np.load(FOLDER / f"counts/{i}.npz")["main"][: len(texts)]
        runs = call(paths, [job(folder, spec, i, 0, 128) for spec in specs])
        for spec, q in zip(specs, runs, strict=True):
            for stop in SHORT:
                use = ascii_bytes <= stop
                z = np.where(use, q, main)
                totals = []
                for j, (_, g) in enumerate(dev):
                    a, b = edges[j : j + 2]
                    m = metrics(truth[j], z[a:b])
                    rows.append(
                        dict(
                            i=i,
                            spec=spec,
                            limit=stop,
                            group=g,
                            used=int(use[a:b].sum()),
                            **m,
                        )
                    )
                    totals.append(round(m["wape"], 2))
                if stop == 128:
                    print(i, spec, totals, flush=True)
    csv_out("ascii.csv", rows, LAB / "scores" / folder)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "screen"))
    ap.add_argument("folder")
    ap.add_argument("specs", nargs="*", default=SPECS)
    ap.add_argument("--ids", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    if args.op == "build":
        build(args.specs)
    else:
        screen(args.folder, args.ids, args.specs)
