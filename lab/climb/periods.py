"""Estimate a local rate for all distinct ASCII pairs and ABBB periods.

Measure the marginal cost of 64 additional bytes. Private-use guards keep
these synthetic strings separate from other panels. The guards occur in
both counts and are never included in the runtime table.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from profiles import PROFILES, ROOT
from reference import oracle

HERE = Path(__file__).resolve().parents[2]
WORK = HERE / "target/climb/periods"
FRONTIER = (0, 3, 5, 6, 8, 11, 12, 15, 17, 21)


def probes():
    for a in range(128):
        for b in range(128):
            if a == b:
                continue
            if a < b:
                yield (128 * a + b, chr(a) + chr(b))
            yield (16384 + 128 * a + b, chr(a) + chr(b) * 3)


def main():
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    WORK.mkdir(exist_ok=True, parents=True)
    inp = WORK / "training.jsonl"
    guard1 = "\ue210"
    guard2 = "\ue231"
    with inp.open("w") as f:
        for _, unit in probes():
            for size in (12, 76):
                text = guard1 + unit * (size // len(unit)) + guard2
                assert len(text) < 96
                print(json.dumps(text), file=f)
    # No reserved data enters the fit. Fail if this probe prefix occurs
    # anywhere in the archived inputs before even invoking the oracle.
    for p in sorted((ROOT / "target/lab/v2").glob("*/texts.jsonl")):
        with p.open() as f:
            if any(
                guard1 in line
                and guard2 in line
                and json.loads(line).startswith(guard1)
                for line in f
            ):
                raise ValueError(f"Check reserved probe markers in {p.name}")
    labels = WORK / "labels.tsv"
    with (
        inp.open("rb") as src,
        labels.open("wb") as dst,
        (WORK / "methods.tsv").open("wb") as methods,
    ):
        subprocess.run(
            oracle(),
            stdin=src,
            stdout=dst,
            stderr=methods,
            env={**os.environ, "LIGHT_ASSETS": str(ROOT / "target/assets")},
            check=True,
        )
    values = np.loadtxt(labels, ndmin=2, dtype=np.int32)
    keys = np.fromiter((k for k, _ in probes()), dtype=np.int32)
    assert values.shape == (2 * len(keys), len(PROFILES))
    rate = np.clip(values[1::2] - values[0::2], 0, 64)
    table = np.zeros((len(PROFILES) + 1, 32768), dtype=np.uint8)
    table[:-1, keys] = rate.T
    table[-1, keys] = np.rint(np.median(rate[:, FRONTIER], axis=1)).astype(np.uint8)
    # Fill in the other orientation for two-byte runs.
    for i in range(128):
        for j in range(i):
            table[:, i * 128 + j] = table[:, j * 128 + i]
    raw = table.tobytes()
    out = HERE / "src/v3/periods.bin"
    if "--check" in sys.argv:
        if out.read_bytes() != raw:
            raise ValueError("Period calibration changed")
    else:
        (WORK / "periods.bin").write_bytes(raw)
    print(len(keys), len(raw), hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
