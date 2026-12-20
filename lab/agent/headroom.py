"""Could an application test the available space before calling any tokenizer?"""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import family_fit
import family_truth
import feedback
import numpy as np
import risk
import search_cases
import tail_inputs
from build import PROJECT, digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT

WORK = ROOT / "headroom"
OUTPUT = REPORT / "headroom"
SRC = HERE / "headroom.rs"
EXE = WORK / "preview"
PINS = HERE / "headroom.json"


def build():
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "--lib",
            "--release",
            "--no-default-features",
            "--features",
            "experimental",
            "--target-dir",
            WORK,
        ],
        cwd=PROJECT,
        check=True,
    )
    lib = WORK / "release" / "libtocolo_light.rlib"
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-Dwarnings",
            "-O",
            "-Clto=thin",
            SRC,
            "--extern",
            f"light={lib}",
            "-L",
            f"dependency={lib.parent / 'deps'}",
            "-o",
            EXE,
        ],
        check=True,
    )


def episodes(panel, k):
    if panel == "web":
        return search_cases.episodes(k)
    if panel == "web2":
        return tail_inputs.data(k)
    assert panel in ("coding", "short")
    return family_truth.raw("short_" + k if panel == "short" else k)


def preview(panel, k, jobs):
    rows = episodes(panel, k)
    method, truth, continuing = next(feedback.inputs(panel, k))
    assert method == "rolling"
    sizes = np.array([[len(s.encode()) for s in row] for row in rows])
    assert truth.shape == (len(EXACT), *sizes.shape)
    with tempfile.TemporaryDirectory(dir=WORK) as folder:
        path = Path(folder) / "payload"
        with path.open("wb") as f:
            for row in rows:
                for chunk in row:
                    f.write(chunk.encode())
        assert path.stat().st_size == sizes.sum()

        def one(j):
            payload = []
            for lengths, reference in zip(sizes, truth[j], strict=True):
                meta = np.column_stack((reference[:-1], lengths[1:])).ravel()
                payload.append(" ".join(map(str, (lengths[0], *meta))))
            output = subprocess.check_output(
                [EXE, family_fit.pack(EXACT[j]), path],
                input=("\n".join(payload) + "\n").encode(),
            )
            full, fresh = (
                np.fromstring(output, sep=" ", dtype="i8")
                .reshape((len(rows), -1, 2))
                .transpose(2, 0, 1)
            )
            np.testing.assert_array_equal(full, continuing[j, :, 1:])
            return fresh

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            estimates = np.stack(list(pool.map(one, range(len(EXACT)))))
    prior = truth[:, :, :-1]
    e = estimates - prior
    difference = e - np.diff(continuing)
    assert np.max(abs(difference)) <= 1
    a = np.broadcast_to(sizes[:, 1:], e.shape)
    total = np.broadcast_to(sizes.cumsum(axis=1)[:, 1:], e.shape)
    actual = np.diff(truth)
    assert (actual > 0).all() and (e > 0).all()
    print(
        panel,
        k,
        e.size,
        "fresh previews, changed by one",
        np.count_nonzero(difference),
        flush=True,
    )
    return prior, actual, e, a, total


def thresholds(p, e, n):
    """Smallest integer amount of free space each policy accepts."""

    def ceil(x, y):
        return (x + y - 1) // y

    always = np.full_like(n, np.iinfo("i8").max)
    never = np.zeros_like(n)
    half = ceil(n, 2)
    guarded = ceil(10 * e, 9)
    yield from [
        ("bytes", n, never),
        ("half", half, never),
        ("quarter", ceil(n, 4), never),
        ("fresh", e, always),
        ("reserve5", ceil(20 * e, 19), always),
        ("reserve10", guarded, always),
        ("whole1", ceil(p + 100 * e, 99), always),
        ("bytes_then_light", np.minimum(n, guarded), n),
        ("half_then_light", np.minimum(half, guarded), half),
    ]


def replay(params, p, d, e, n, total):
    for name, limit, screen in thresholds(p, e, n):
        meta = {**params, "rule": name}
        over = np.maximum(0, d - limit)
        excess = np.maximum(0, limit - d)
        windows = {
            **meta,
            "updates": int(e.size),
            "danger": int((over > 0).sum()),
            "max_shortfall": int(over.max()),
            "unsafe_slots": int(over.sum()),
            "excess_slots": int(excess.sum()),
            "growth": int(d.sum()),
        }
        examples = []
        for cap in risk.LIMITS:
            room = cap - p
            ok = room >= 0
            overflow = ok & (d > room)
            light = ok & (room < screen)
            verify = ok & (room < limit)
            if name == "whole1":
                np.testing.assert_array_equal(verify, ok & (100 * (p + e) > 99 * cap))
            if name.endswith("_then_light"):
                np.testing.assert_array_equal(verify, light & (10 * e > 9 * room))
            miss = overflow & ~verify
            examples.append(
                {
                    **meta,
                    "budget": cap,
                    "decisions": int(ok.sum()),
                    "crossings": int(overflow.sum()),
                    "light": int(light.sum()),
                    "exact": int(verify.sum()),
                    "missed": int(miss.sum()),
                    "largest_miss": int((d - room)[miss].max(initial=0)),
                    "new_bytes": int(n[ok].sum()),
                    "light_bytes": int(n[light].sum()),
                    "request_bytes": int(total[ok].sum()),
                    "exact_bytes": int(total[verify].sum()),
                }
            )
        yield windows, examples


def boundary_checks():
    # Small independent scalar definitions at every possible disputed
    # boundary, including equality and the two-stage short circuit.
    grid = np.indices((7, 10, 6)) + 1
    p, e, n = grid
    for room in range(18):
        zero = np.zeros_like(e, dtype=bool)
        first = 10 * e <= 9 * room
        accepts = {
            "bytes": (n <= room, zero),
            "half": (n <= 2 * room, zero),
            "quarter": (n <= 4 * room, zero),
            "fresh": (e <= room, ~zero),
            "reserve5": (100 * e <= 95 * room, ~zero),
            "reserve10": (first, ~zero),
            "whole1": (100 * (p + e) <= 99 * (p + room), ~zero),
            "bytes_then_light": ((n <= room) | first, n > room),
            "half_then_light": ((n <= 2 * room) | first, n > 2 * room),
        }
        for key, threshold, screen in thresholds(p, e, n):
            yes, use = accepts.pop(key)
            np.testing.assert_array_equal(yes, room >= threshold)
            np.testing.assert_array_equal(use, room < screen)
        assert not accepts
    for actual in range(13):
        for threshold in range(13):
            mis = [h for h in range(13) if h < actual and h >= threshold]
            extra = [h for h in range(13) if h >= actual and h < threshold]
            assert len(mis) == max(0, actual - threshold)
            assert len(extra) == max(0, threshold - actual)


def main(rebuild, jobs):
    boundary_checks()
    if rebuild:
        build()
    family_fit.check()
    windows, budgets = [], []
    for panel in feedback.PANELS:
        for k in ("records", "plain"):
            meta = {"panel": panel, "format": k}
            for w, r in replay(meta, *preview(panel, k, jobs)):
                windows.append(w)
                budgets.extend(r)
    pin(
        PINS,
        {
            "rust": digest(SRC),
            "worker": digest(EXE),
            "protocol": digest(HERE / "HEADROOM.md"),
            "inputs": digest(feedback.PINS),
            "tables": digest(family_fit.PINS),
            "cases": sum(r["updates"] for r in windows if r["rule"] == "fresh"),
        },
    )
    csv_out("windows.csv", windows, OUTPUT)
    csv_out("budgets.csv", budgets, OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("check", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    main(args.op == "check", args.jobs)
