"""Development evidence only. Earlier texts are excluded from fitting."""

import numpy as np
import stand_run
import stand_screen as prev
from cache_lab import LAB, csv_out
from center_fit import GRID, PILOT

OUT = LAB / "center"
BANDS = ("tiny", "requests", "chunks", "big")


def study(ids, keys):
    names, texts = prev.cases()
    n, small, large, geometry, short, offsets = stand_run.plan(texts)
    groups = {g: (names == g) & (n > 512) & large for g in dict.fromkeys(names)}
    groups = {k: v for k, v in groups.items() if v.sum() >= 20}
    assert len(groups) == 13
    groups.update(
        tiny=small,
        requests=(n <= 512) & large,
        chunks=(n > 512) & (n <= 4096) & large,
        big=(n > 4096) & large,
    )
    spec = "p16+h16"
    rows = []
    for i in ids:
        y = np.concatenate(
            [
                np.load(LAB / f"{folder}/{i}.npz")["y"]
                for folder in ("validation", "scored", "followup")
            ]
        )
        base = prev.load(i, "long", spec)
        for k in ("original", *keys):
            raw = base if k == "original" else (OUT / f"{k}-{i}.bin").read_bytes()
            assert len(raw) == 131072
            guess = np.zeros_like(n)
            both = np.add.reduceat(prev.lookup(spec, raw)(short), offsets, dtype="i8")
            guess[small] = np.clip((both + 128) // 128, 1, n[small])
            guess[large] = prev.evaluate(geometry, spec, raw)
            for g, take in groups.items():
                diff = (guess - y)[take]
                total = y[take].sum()
                rows.append(
                    {
                        "profile": i,
                        "method": k,
                        "group": g,
                        "n": take.sum(),
                        "absolute": abs(diff).sum(),
                        "signed": diff.sum(),
                        "tokens": total,
                        "wape": 100 * abs(diff).sum() / total,
                        "bias": 100 * diff.sum() / total,
                        "outside5": (20 * abs(diff) > y[take]).sum(),
                        "under10": (10 * guess[take] < 9 * y[take]).sum(),
                        "max_under": max(0, -diff.min()),
                        "max_over": max(0, diff.max()),
                    }
                )
        print("scored", i, flush=True)
    csv_out("calibration_dev.csv", rows, OUT)
    summ = []
    for k in dict.fromkeys(r["method"] for r in rows):
        all_ = [r for r in rows if r["method"] == k]
        panels = [r for r in all_ if r["group"] not in BANDS]
        pooled = []
        for b in BANDS:
            rr = [r for r in all_ if r["group"] == b]
            pooled.append(
                (
                    100 * sum(x["absolute"] for x in rr) / sum(x["tokens"] for x in rr),
                    max(x["wape"] for x in rr),
                    100 * sum(x["signed"] for x in rr) / sum(x["tokens"] for x in rr),
                    100 * sum(x["under10"] for x in rr) / sum(x["n"] for x in rr),
                )
            )
        stats = np.array([[r["wape"], abs(r["bias"])] for r in panels])
        row = {
            "method": k,
            "pass": int((stats[:, 0] <= 5).sum()),
            "total": len(panels),
            "median": np.median(stats[:, 0]),
            "mean": np.mean(stats[:, 0]),
            "worst": np.max(stats[:, 0]),
            "bias": np.median(stats[:, 1]),
            **{
                b + "_" + f: pooled[i][j]
                for i, b in enumerate(BANDS)
                for j, f in enumerate(("wape", "worst", "bias", "under10"))
            },
        }
        summ.append(
            {
                key: round(float(value), 6) if isinstance(value, np.floating) else value
                for key, value in row.items()
            }
        )
        print(
            k,
            " ".join(str(round(float(v), 3)) for v in list(row.values())[1:]),
            flush=True,
        )
    csv_out("calibration_dev.csv", summ)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    study(PILOT, [f"{p}-{c:g}" for p, c in GRID])
