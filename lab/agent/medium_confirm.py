"""Repeat the fixed medium winner on the next tasks, paired by original issue."""

import argparse
import os
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import compare
import medium_cases as cases
import medium_sweep as sweep
import medium_time as speed
import numpy as np
import pair_check
import recheck_truth as labels
import sampling_probe
import trial_source as trial
from adapt_inputs import read
from build import PIN, digest, put, verify_export
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE

WORK = sweep.WORK / "confirm"
REPORT = sweep.OUTPUT / "confirm"
META = WORK / "answers.json"
REF = WORK / "check"
NAMES = ("regular", "sampled", "before", "chosen", "new")


def choice():
    c = read(cases.CHOICE)
    assert c["plan"] == digest(cases.PLAN)
    assert c["panels"] == digest(cases.META)
    assert c["sweep"] == digest(sweep.META)
    assert c["ranking"] == digest(speed.OUTPUT / "selection.csv")
    assert c["previous"] == digest(labels.CHOICE)
    assert c["winner"] in speed.methods()[1:]
    assert c["layout"] == list(sweep.LAYOUTS[c["winner"]])
    return c["winner"]


def path(p, f):
    return WORK / p / f


def medium(n):
    return (n >= 32768) & (n < 131072)


def prepare():
    trial.verified()
    verify_export()
    assert read(speed.META) == speed.signature()
    assert read(sweep.META)["reference"] == digest(HERE / "medium_reference.rs")
    # Rebuild the direct-division reference for one frozen layout only.
    src = sweep.WORK / "coverage.rs"
    left, other = src.read_text().split("const CONFIG:")
    right = other[other.index(";") + 1 :].replace("0..8u32", "0..1u32")
    assert "for shift in 0..1u32" in right
    spec = str([sweep.LAYOUTS[choice()]]).lower()
    put(
        REF.with_suffix(".rs"),
        (
            left
            + "const CONFIG:&[(usize,usize,usize,usize,bool)]=&"
            + spec
            + ";"
            + right
        ).encode(),
    )
    subprocess.run(
        ["rustc", "--edition=2024", "-O", REF.with_suffix(".rs"), "-o", REF], check=True
    )
    for p, f in product(cases.PANELS, cases.base.FORMATS):
        folder = path(p, f)
        v = ["".join(parts) for parts in cases.episodes(p, f)]
        pin(folder / "text.json", v)
        lengths = [len(s.encode()) for s in v]
        pin(folder / "sizes.json", lengths)
        with (folder / "medium.bin").open("wb") as dst:
            for n, s in zip(lengths, v, strict=True):
                if medium(n):
                    dst.write(struct.pack("<I", n) + s.encode())


def score(job):
    p, f, i = job
    folder = path(p, f)
    data = folder / "text.json"
    texts = read(data)
    mid = medium(np.array(read(folder / "sizes.json")))
    encode = labels.counter(i)
    truth = np.array([encode(s) for s in texts], dtype="i8")
    assert truth.shape == (cases.PANELS[p],) and truth.min() > 0
    out = []
    for k in NAMES:
        exe = compare.EXE if k in ("regular", "sampled") else trial.EXE
        actual = pair_check.values(
            speed.EXE if k == "new" else exe, [data], i, choice() if k == "new" else k
        )
        out.append(actual)
    np.testing.assert_array_equal(out[0], truth)
    np.testing.assert_array_equal(out[-1][~mid], out[-2][~mid])
    scalar = subprocess.check_output([REF, trial.pack(i), folder / "medium.bin"])
    np.testing.assert_array_equal(out[-1][mid], np.frombuffer(scalar, dtype="<i8"))
    pin(folder / f"{i}.json", np.stack(out).tolist())
    print(p, f, i, len(texts), int(mid.sum()), "verified", flush=True)


def signature():
    return {
        "plan": digest(cases.CHOICE),
        "settings": digest(speed.META),
        "script": digest(HERE / "medium_confirm.py"),
        "full": PIN,
        "counter": digest(compare.EXE),
        "worker": digest(speed.EXE),
        "reference": digest(REF),
        "data": {
            p: {
                f: {
                    k: digest(path(p, f) / k)
                    for k in (
                        "text.json",
                        "sizes.json",
                        "medium.bin",
                        *(f"{i}.json" for i in EXACT),
                    )
                }
                for f in cases.base.FORMATS
            }
            for p in cases.PANELS
        },
    }


def estimates(p):
    a = np.array(
        [[read(path(p, f) / f"{i}.json") for i in EXACT] for f in cases.base.FORMATS],
        dtype="i8",
    )
    sizes = np.array([read(path(p, f) / "sizes.json") for f in cases.base.FORMATS])
    assert a.shape == (2, len(EXACT), len(NAMES), cases.PANELS[p]) and a.min() > 0
    return {k: a[:, :, j, :] for j, k in enumerate(NAMES)}, sizes


def boot(p, subset, y, a, b, keep, seed):
    # Keep all profiles and both formats of a question in one bootstrap draw.
    # The medium subset may retain only one rendering of the pair.
    def sums(x):
        return (x * keep).sum(axis=(0, 1))

    valid = keep.any(axis=(0, 1))
    x, z = abs(a - y), abs(b - y)
    dtype = np.int64
    r = np.column_stack(
        (
            sums(z - x),
            sums(y),
            sums((20 * z > y).astype(dtype) - (20 * x > y)),
            sums(np.ones_like(y)),
        )
    )[valid]
    rng = np.random.default_rng(seed)
    sim = rng.multinomial(len(r), np.full(len(r), 1 / len(r)), size=10000) @ r
    total = r.sum(axis=0)
    for j, name in ((0, "wape"), (2, "outside5")):
        lo, hi = np.quantile(100 * sim[:, j] / sim[:, j + 1], (0.025, 0.975))
        yield {
            "panel": p,
            "subset": subset,
            "metric": name,
            "units": len(r),
            "n": int(total[3]),
            "difference": round(100 * total[j] / total[j + 1], 6),
            "low": round(lo, 6),
            "high": round(hi, 6),
            "resolved": int((keep & (20 * x > y) & (20 * z <= y)).sum()),
            "introduced": int((keep & (20 * x <= y) & (20 * z > y)).sum()),
        }


def report():
    assert read(META) == signature()
    summary = []
    paired = []
    for j, p in enumerate(cases.PANELS):
        scores, sizes = estimates(p)
        y = scores["regular"]
        mid = np.broadcast_to(medium(sizes[:, None, :]), y.shape)
        for q, (subset, keep) in enumerate(
            (("all", np.ones_like(mid)), ("medium", mid))
        ):
            for k, x in scores.items():
                stats = sampling_probe.metrics(y[keep], x[keep])
                summary.append({"panel": p, "subset": subset, "method": k, **stats})
            paired.extend(
                boot(
                    p,
                    subset,
                    y,
                    scores["chosen"],
                    scores["new"],
                    keep,
                    74592 + j * 2 + q,
                )
            )
    csv_out("accuracy.csv", summary, REPORT)
    csv_out("paired.csv", paired, REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("run", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        prepare()
        os.environ.update(RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(score, product(cases.PANELS, cases.base.FORMATS, EXACT)))
        pin(META, signature())
    report()
