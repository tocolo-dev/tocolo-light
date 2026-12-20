"""Explore smaller payloads on earlier development panels, keeping scores fixed."""

import numpy as np
import recount
import stand_screen as screen
from cache_lab import LAB, csv_out
from labels import EXACT

CASES = (
    (4096, 32),
    (4096, 64),
    (4096, 128),
    (2048, 16),
    (2048, 32),
    (2048, 64),
    (2048, 128),
    (1024, 16),
    (1024, 32),
    (1024, 64),
    (512, 16),
    (512, 32),
)


def study():
    names, texts = screen.cases()
    mask = np.array(
        [len(s.encode()) > 512 and len(set(s.encode())) > 10 for s in texts]
    )
    names = names[mask]
    texts = [s for s, k in zip(texts, mask, strict=True) if k]
    size = np.array([len(s.encode()) for s in texts])
    groups = {g: names == g for g in dict.fromkeys(names)}
    groups = {g: r for g, r in groups.items() if r.sum() >= 20}
    assert len(groups) == 13
    counts = []
    for i in EXACT:
        truth = np.concatenate(
            [
                np.load(LAB / f"{p}/{i}.npz")["y"]
                for p in ("validation", "scored", "followup")
            ]
        )
        counts.append(truth[mask])
    truth = np.stack(counts)
    tables = [screen.load(i, "long", "p16+h16") for i in EXACT]
    rows = []
    for limit, block in CASES:
        layout = recount.plan(texts, limit=limit, block=block)
        np.testing.assert_array_equal(layout[0], size)
        guess = np.stack([screen.evaluate(layout, "p16+h16", raw) for raw in tables])
        delta = guess - truth
        absolute = abs(delta)
        w = np.array(
            [100 * absolute[:, m].sum(1) / truth[:, m].sum(1) for m in groups.values()]
        )
        at = np.unravel_index(w.argmax(), w.shape)

        data = {
            "limit": limit,
            "block": block,
            "texts": len(size),
            "sampled": int((layout[1] != layout[2]).sum()),
            "payload": int(np.where(layout[1] == layout[2], size, layout[2] * 2).sum()),
            "cells": w.size,
            "passes": int((w <= 5).sum()),
            "median_wape": np.median(w),
            "mean_wape": w.mean(),
            "worst_wape": w.max(),
            "group": list(groups)[at[0]],
            "profile": EXACT[at[1]],
            "under10_pct": (10 * delta < -truth).mean() * 100,
        }
        for k, m in [
            ("through2048", size <= 2048),
            ("through4096", (size > 2048) & (size <= 4096)),
            ("through32k", (size > 4096) & (size < 32768)),
            ("over32k", size >= 32768),
        ]:
            relative = 100 * absolute[:, m].sum(1) / truth[:, m].sum(1)
            data[k + "_avg"] = relative.mean()
            data[k + "_max"] = relative.max()
        rows.append(
            {
                k: round(float(v), 5) if isinstance(v, np.floating) else v
                for k, v in data.items()
            }
        )
        print(*rows[-1].values(), flush=True)
        del layout
    csv_out("budgets_dev.csv", rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    study()
