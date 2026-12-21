"""Development-only error decomposition. Never open the new validation or final set."""

import argparse
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

import feedback
import fixed_transfer
import headroom
import numpy as np
import search_eval
import tail_fit
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT

WORK = ROOT / "probe"
SRC = HERE / "probe.rs"
EXE = WORK / "probe"
OUTPUT = REPORT / "probe"
PANELS = ("coding", "short", "web", "web2")
FORMATS = ("records", "plain")
PACKS = ("w0-b1", "w1-b1", "w4-b1", "w1-b4", "w4-b4", "w0-b4")
METHODS = (
    "scan",
    "current",
    "parity",
    "w16",
    "w16_less",
    "w16_plus",
    "w24_plus",
    "b768",
    "b1024",
    "w48",
    "w64",
    "stride4",
    "parity4",
    "stride6",
)
KEYS = [(p, f) for p in PANELS for f in FORMATS]


def metrics(y, x):
    assert x.shape == y.shape and y.min() > 0 and x.min() > 0
    n = y.size
    d = (x - y).ravel()
    t = y.ravel()
    rel = 100 * d / t
    worst = max(1, (n + 99) // 100)

    def number(r):
        return round(float(r), 6)

    return {
        "n": n,
        "tokens": int(t.sum()),
        "absolute": int(abs(d).sum()),
        "signed": int(d.sum()),
        "wape": number(100 * abs(d).sum() / t.sum()),
        "bias": number(100 * d.sum() / t.sum()),
        "p50": number(np.median(abs(rel))),
        "p95": number(np.quantile(abs(rel), 0.95, method="higher")),
        "p99": number(np.quantile(abs(rel), 0.99, method="higher")),
        "tail_mean": number(np.partition(abs(rel), -worst)[-worst:].mean()),
        "token_tail": number(np.partition(abs(d), -worst)[-worst:].mean()),
        "worst_under": int(max(0, -d.min())),
        "worst_over": int(max(0, d.max())),
        "under_pct": number(max(0.0, -rel.min())),
        "over_pct": number(max(0.0, rel.max())),
        "under512": int((d <= -512).sum()),
        "over512": int((d >= 512).sum()),
        "under5": int((20 * d < -t).sum()),
        "over5": int((20 * d > t).sum()),
        "under10": int((10 * d < -t).sum()),
        "over10": int((10 * d > t).sum()),
    }


def build():
    WORK.mkdir(exist_ok=True)
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", SRC, "-o", EXE], check=True
    )


def path(p, f):
    return WORK / f"{p}-{f}.bin"


def prepare():
    for p, f in KEYS:
        parts = headroom.episodes(p, f)
        with path(p, f).open("wb") as out:
            for entry in parts:
                text = "".join(entry).encode()
                out.write(struct.pack("<I", len(text)))
                out.write(text)
        _, y, _ = next(feedback.inputs(p, f))
        ctrl = np.stack([fixed_transfer.control(p, f, i)[:, -1] for i in EXACT])
        assert y.shape[:-1] == ctrl.shape
        assert y.shape[1] == len(parts)
        np.save(WORK / f"{p}-{f}-y.npy", y[:, :, -1])
        np.save(WORK / f"{p}-{f}-x.npy", ctrl)
        if p == "web":
            scan = np.stack(
                [search_eval.data(f, i)[1]["dual_scan"][:, -1] for i in EXACT]
            )
            np.save(WORK / f"{p}-{f}-scan.npy", scan)
        print(p, f, len(parts), "requests", flush=True)


def targets(p, f):
    return np.load(WORK / f"{p}-{f}-y.npy")


def run(jobs):
    hashes = read(tail_fit.PINS)["tables"]
    sources = [path(*k) for k in KEYS]
    sizes = [targets(*k).shape[1] for k in KEYS]
    cuts = np.cumsum([0, *sizes])

    def task(i):
        pack = tail_fit.pack(name, i)
        assert digest(pack) == hashes[name][str(i)]
        output = subprocess.check_output([EXE, pack, *sources])
        return np.frombuffer(output, dtype="<i8").reshape(sum(sizes), len(METHODS))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name in PACKS:
            results = np.stack(list(pool.map(task, EXACT)))
            for j, (p, f) in enumerate(KEYS):
                vals = results[:, cuts[j] : cuts[j + 1]]
                if name == "w0-b1":
                    np.testing.assert_array_equal(
                        vals[:, :, 1], np.load(WORK / f"{p}-{f}-x.npy")
                    )
                    if p == "web":
                        np.testing.assert_array_equal(
                            vals[:, :, 0], np.load(WORK / f"{p}-{f}-scan.npy")
                        )
                np.save(WORK / f"{p}-{f}-{name}.npy", vals)
            print(name, results.shape, flush=True)


def summarize():
    spec = {
        "rust": digest(SRC),
        "training": digest(tail_fit.PINS),
        "methods": list(METHODS),
        "packs": list(PACKS),
        "data": {
            x.name: digest(x)
            for x in sorted(WORK.iterdir())
            if x.suffix in {".bin", ".npy"}
        },
    }
    pin(WORK / "inputs.json", spec)
    groups = {"coding": ("coding",), "short": ("short",), "search": ("web", "web2")}
    records = []
    for k, members in groups.items():
        parts = [(p, f) for p, f in KEYS if p in members]
        y = np.concatenate([targets(p, f) for p, f in parts], axis=1)
        for pack in PACKS:
            x = np.concatenate(
                [np.load(WORK / f"{p}-{f}-{pack}.npy") for p, f in parts], axis=1
            )
            for j, name in enumerate(METHODS):
                v = x[:, :, j]
                m = metrics(y, v)
                err = abs(v - x[:, :, 0])
                records.append(
                    {
                        "panel": k,
                        "pack": pack,
                        "sample": name,
                        **m,
                        "diff_vs_scan": round(100 * float(err.sum()) / int(y.sum()), 6),
                        "max_vs_scan": int(err.max()),
                    }
                )
    csv_out("errors.csv", records, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        build()
        prepare()
        run(args.jobs)
    summarize()
