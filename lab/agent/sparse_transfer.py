"""Check the original sparse Rust loops against new packs and saved agent turns."""

import argparse
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import energy
import family_fit
import feedback
import headroom
import numpy as np
import residual_worker as rust
import residuals
from adapt_inputs import read
from build import digest
from cache_lab import csv_out, json_out
from labels import EXACT, model
from traces import HERE, REPORT, ROOT

SPARSE = ("three", "none_two_2", "none_four_3", "none_four_4")
OUTPUT = REPORT / "sparse"
TOTALS = (
    "observations",
    "tokens",
    "abs_error",
    "under10",
    "over10",
    "under512",
    "severe",
)


def replay(path, source, i, method, weights):
    mask, gain = rust.shape(method)
    name = f"update-{mask}-{int(2 * gain)}:{model(i)}"
    pack = path / f"{method}-{i}.bin"
    pack.write_bytes(weights)
    with energy.worker(str(rust.EXE), [source, pack], name) as (_, n, cmd):
        assert cmd("seed", 1) > 0 and cmd("advance", 1) > 0
        return np.asarray(cmd("values", 0)).reshape(-1, n).T


def estimates(i, geometry, path, source, truth, previous):
    words, phase, starts = geometry
    raw = family_fit.pack(i).read_bytes()[8:]
    base = np.frombuffer(raw, "u1", 65536).astype("i2") - 64
    extra = np.frombuffer(raw, "i1", 65536, 65536).astype("i2")
    truncated = np.rint(4 * extra / 3).clip(-128, 127).astype("i1")
    slots = (words * np.uint32(0x9E3779B9)) >> 16
    delta = np.diff(truth)
    for m, step, weight in (
        ("rolling", 1, 1),
        ("three", 4, 1),
        ("none_two_2", 2, 2),
        ("none_four_3", 4, 3),
        ("none_four_4", 4, 4),
    ):
        units = base[words & 65535]
        # Independent scalar positions. The first term removes the
        # previous contribution at the right-hand edge of the prefix.
        packed = raw
        if m == "three":
            packed = raw[:65536] + truncated.tobytes()
            units += truncated[slots] * (phase % 4 != 3)
        else:
            units += weight * extra[slots] * (phase % step == 0)
        units[starts] *= -1
        growth = np.add.reduceat(units, starts, dtype="i8").reshape(delta.shape)
        expected = truth[:, :1] + (growth.cumsum(axis=1) + 32) // 64
        actual = previous if m == "rolling" else replay(path, source, i, m, packed)
        np.testing.assert_array_equal(actual[:, 0], truth[:, 0])
        np.testing.assert_array_equal(actual[:, 1:], expected, err_msg=f"{i}/{m}")
        yield m, delta, delta - np.diff(actual)


def check_panel(panel, key, jobs):
    rows = headroom.episodes(panel, key)
    kind, y, full = next(feedback.inputs(panel, key))
    assert kind == "rolling" and y.shape[1:] == (len(rows), len(rows[0]))
    geometry = residuals.points(rows, updates=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        path = Path(folder)

        def score(j):
            i = EXACT[j]
            cases = path / f"input-{i}.json"
            json_out(
                cases, [[row, int(n)] for row, n in zip(rows, y[j, :, 0], strict=True)]
            )
            for m, t, d in estimates(i, geometry, path, cases, y[j], full[j]):
                yield {
                    "panel": panel,
                    "format": key,
                    "method": m,
                    "profile": i,
                    "observations": int(t.size),
                    "tokens": int(t.sum()),
                    "abs_error": int(abs(d).sum()),
                    "wape": round(100 * int(abs(d).sum()) / int(t.sum()), 6),
                    "under10": int((10 * d > t).sum()),
                    "over10": int((-10 * d > t).sum()),
                    "under512": int((d >= 512).sum()),
                    "severe": int(((d >= 512) & (10 * d > t)).sum()),
                    "worst": int(d.max(initial=0)),
                }

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            outputs = pool.map(lambda j: list(score(j)), range(len(EXACT)))
            result = [r for group in outputs for r in group]
    print(panel, key, sum(r["observations"] for r in result), "checked", flush=True)
    return result


def summarize(rows):
    for panel in feedback.PANELS:
        for k in ("records", "plain"):
            index = {
                (r["method"], r["profile"]): r
                for r in rows
                if (r["panel"], r["format"]) == (panel, k)
            }
            assert len(index) == (1 + len(SPARSE)) * len(EXACT)
            for method in ("rolling", *SPARSE):
                part = [index[method, i] for i in EXACT]
                sums = {f: sum(r[f] for r in part) for f in TOTALS}
                yield {
                    "panel": panel,
                    "format": k,
                    "method": method,
                    **sums,
                    "wape": round(100 * sums["abs_error"] / sums["tokens"], 6),
                    "passed": sum(r["wape"] <= 5 for r in part),
                    "new_failures": sum(
                        index["rolling", i]["wape"] <= 5 < index[method, i]["wape"]
                        for i in EXACT
                    ),
                    "worst_wape": max(r["wape"] for r in part),
                    "worst": max(r["worst"] for r in part),
                }


def main(jobs):
    family_fit.check()
    assert digest(HERE / "sparse.rs") == read(HERE / "residual_packs.json")["source"]
    assert (rust.CRATE / "src/sparse.rs").read_bytes() == (
        HERE / "sparse.rs"
    ).read_bytes()
    assert (rust.CRATE / "src/main.rs").read_text() == rust.source()
    rows = []
    for panel in feedback.PANELS:
        for key in ("records", "plain"):
            rows.extend(check_panel(panel, key, jobs))
    csv_out("accuracy.csv", rows, OUTPUT)
    csv_out("summary.csv", list(summarize(rows)), OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    main(args.jobs)
