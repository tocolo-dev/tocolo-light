"""Compress aggregate scalar split rates to two bits per covered scalar.

Only ordinal difficulty bands are shipped. No token IDs or pieces are read.
"""

import json
import os
import subprocess

import numpy as np
from profiles import PANEL, PROFILES, ROOT
from reference import oracle

# Half-open ranges and thresholds on the number of extra tokens produced by
# the v1 panel's exact local counters together. Avoid an all-or-nothing CJK average.
RANGES = [
    (0x4E00, 0xA000, [2, 6, 14]),
    (0xAC00, 0xD7A4, [2, 6, 16]),
    (0x1F300, 0x1FB00, [19, 26, 34]),
]
OUT = ROOT / "target/lab"


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(chr(i)) + "\n" for a, b, _ in RANGES for i in range(a, b)
    )
    with (OUT / "tiers.tsv").open("wb") as out, (OUT / "tiers.log").open("wb") as log:
        subprocess.run(
            oracle(),
            input=payload.encode(),
            stdout=out,
            stderr=log,
            check=True,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
        )
    rows = np.loadtxt(OUT / "tiers.tsv", dtype=int)
    columns = [i for i, p in enumerate(PROFILES[:PANEL]) if p[2] == "exact"]
    if len(columns) != 18:
        raise ValueError("Review Unicode tier thresholds after changing profiles")
    means = []
    result = bytearray()
    for a, b, thresholds in RANGES:
        counts, rows = rows[: b - a], rows[b - a :]
        extra = (counts[:, columns] - 1).sum(axis=1)
        tiers = np.digitize(extra, thresholds)
        for k in range(4):
            means.append(counts[tiers == k].mean(axis=0))
        for i in range(0, len(tiers), 4):
            result.append(
                sum(int(v) << (j * 2) for j, v in enumerate(tiers[i : i + 4]))
            )
    (ROOT / "src/tiers.bin").write_bytes(result)
    np.savetxt(OUT / "tier-priors.tsv", np.array(means), fmt="%.8f")


if __name__ == "__main__":
    generate()
