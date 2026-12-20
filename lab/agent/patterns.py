"""Check fixed sample positions on periodic data before testing them on new issues."""

import random
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import grid
import numpy as np
from cache_lab import csv_out
from prefix import adjust
from traces import REPORT, episodes
from truth import MODELS

SHAPES = (
    (1024, 8),
    (1024, 32),
    (1024, 64),
    (2048, 16),
    (2048, 32),
    (2048, 64),
    (4096, 32),
    (4096, 64),
    (4096, 128),
    (8192, 64),
    (8192, 128),
    (8192, 256),
)
POSITIONS = ("middle", "strata", "reverse", "golden")


def repeated():
    # A pair of regions with very different densities, offset relative
    # to a regular record boundary. No external tokenizer is assumed.
    rng = random.Random(338723)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    text = "The job finished and the log was saved in the project folder.\n"
    for period in (512, 1024, 2048, 4096, 8192, 16384):
        for part in (period // 4, period // 2):
            first = (text * (part // len(text) + 1))[:part]
            record = first + "".join(rng.choices(alphabet, k=period - part))
            for j in range(8):
                start = j * period // 8
                block = record[start:] + record[:start]
                yield [block * (131072 // period) + block[:6]]


def evaluate(i, geo):
    y = ac.read(i)
    true = y["truth"]
    seed = true[:, 0, None]
    targets = {"whole": true[:, -1], "advance": np.diff(true)}
    probe = y["pair"][:, 0, None]
    for kind, g in geo.items():
        plan = grid.prepare(i, g)
        target = targets.get(kind)
        action = "advance" if kind == "advance" else "whole"
        if kind == "periodic":
            target = grid.predict(plan, true, "whole")
        for limit, width in SHAPES:
            for placement in POSITIONS:
                p = grid.predict(plan, true, action, limit, width, placement)
                if kind == "advance":
                    p = adjust(p, seed, probe, 2)
                    p = np.diff(p, prepend=seed, axis=1)
                yield {
                    "profile": i,
                    "operation": kind,
                    "payload": limit,
                    "width": width,
                    "placement": placement,
                    **ac.stats(target, p),
                }


def main():
    data = episodes()
    geo = {kind: grid.points(data, kind) for kind in ("whole", "advance")}
    geo["periodic"] = grid.points(list(repeated()), "whole")
    with ThreadPoolExecutor(max_workers=len(MODELS)) as pool:
        rows = pool.map(lambda i: list(evaluate(i, geo)), MODELS)
        csv_out("patterns.csv", [x for profile in rows for x in profile], REPORT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
