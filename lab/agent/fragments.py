"""Split the same tool outputs into smaller valid UTF-8 writes and compare joins."""

import json

import agent_counts as ac
import energy
import numpy as np
from build import put
from cache_lab import csv_out
from labels import model
from native import EXE
from traces import ISSUES, REPORT, ROOT, STEPS, episodes
from truth import MODELS

SPLITS = (1, 8, 64)
STABLE = ("rolling", "both", "both_scan", "auto", "scan", "legacy")
METHODS = (*STABLE, "pair_add", "bytes_add")


def split(text, n):
    # Fixed count of valid pieces. Keep every Unicode scalar intact.
    assert len(text) >= n
    pieces = [text[j * len(text) // n : (j + 1) * len(text) // n] for j in range(n)]
    assert all(pieces) and "".join(pieces) == text
    return pieces


def predict(i, k, file, n):
    with energy.worker(str(EXE), [file], k + ":" + model(i)) as (_, size, cmd):
        assert size == ISSUES
        assert cmd("seed", 1) > 0 and cmd("advance", 1) > 0
        raw = np.array(cmd("values", 0), dtype=np.int64).reshape(1 + STEPS * n, size)
    return raw[::n].T


def report():
    data = episodes()
    rows = []
    f = ROOT / "fragmented.json"
    for n in SPLITS:
        replays = [[x[0], *[p for s in x[1:] for p in split(s, n)]] for x in data]
        typical = round(
            float(np.median([len(s.encode()) for x in replays for s in x[1:]])), 1
        )
        for i in MODELS:
            values = ac.read(i)
            y = values["truth"]
            put(
                f,
                json.dumps(
                    [[x, int(v)] for x, v in zip(replays, y[:, 0], strict=True)],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode(),
            )
            for k in METHODS:
                p = values[k] if n == 1 else predict(i, k, f, n)
                if k in STABLE:
                    np.testing.assert_array_equal(p, values[k], err_msg=k)
                rows.append(
                    {
                        "profile": i,
                        "method": k,
                        "writes_per_turn": n,
                        "median_write_bytes": typical,
                        "changed_totals": int((p[:, 1:] != values[k][:, 1:]).sum()),
                        "max_change": int(abs(p - values[k]).max()),
                        **ac.stats(np.diff(y), np.diff(p)),
                    }
                )
            print("checked fragmented input", n, model(i), flush=True)
    csv_out("fragments.csv", rows, REPORT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    report()
