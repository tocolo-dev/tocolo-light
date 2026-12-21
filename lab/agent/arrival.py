"""Replicate unchanged-sample read orders on natural agent histories and new sizes."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import compare
import family_fit
import feedback
import fixed_transfer
import gather
import headroom
import numpy as np
import pair_check
import scale
from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest, verify_export
from cache_lab import HERE as CACHE
from cache_lab import LAB, PILOT, csv_out, export_core, json_out
from confirm_build import change
from guard_report import guard, sensitivity
from labels import EXACT
from quiet import trace
from residual_cases import pin
from study import Study
from traces import HERE, REPORT, ROOT
from truth import encoder

FOLDER = ROOT / "arrival"
CRATE = LAB / "arrival-worker"
EXE = CRATE / "target/release/cascade"
OUTPUT = REPORT / "arrival"
SIZES = (48, 80, 112, 224, 320, 448)
NATURAL = {"coding": "records", "web": "records", "web2": "plain"}
GROUPS = (*NATURAL, *(f"k{n}" for n in SIZES))
# "edges" is the existing archive key for the start and end of each group.
ORDERS = ("stage", "lane", "endpoints", "queue", "stage_if", "edges_if")
assert tuple("edges" if k == "endpoints" else k for k in ORDERS[:4]) == gather.WAYS
METHODS = ("regular", "sampled", "sample1024", "bytes4", "pair128", *ORDERS)
LENGTH_BATCH = 1024


def path(g):
    return FOLDER / "cases" / f"{g}.json"


STUDY = Study(FOLDER, EXE, GROUPS, METHODS, path, (), repeat=1, gap_ms=GAP_MS)


def core(path, src):
    text = gather.source(path, src)
    if path == "src/v3/segmented.rs":
        original = "super::gather::scan::<WAY>(self, count, chunk)"
        decision = """if WAY >= 5 && n < 12 * cap {
            (0..count).map(|i| self.section::<2>(chunk(i))).sum()
        } else if WAY == 5 {
            super::gather::scan::<1>(self, count, chunk)
        } else if WAY == 6 {
            super::gather::scan::<3>(self, count, chunk)
        } else {
            super::gather::scan::<WAY>(self, count, chunk)
        }"""
        text = change(text, original, decision)
    return text


def main_source():
    src = (CACHE / "compare.rs").read_text()
    start = "    let start = Instant::now();\n    match name {"
    src = change(src, start, scale.POOL + start)
    ops = []
    for way, key in enumerate(("pair128", *ORDERS)):
        call = "tokens" if way == 0 else f"read_group::<{way},false>"
        ops.append(f"""
        "{key}" => {{
            let p=Estimator::new(model).unwrap().profile();
            let file=format!("agentlab/families/all4-1-{{}}.tlp",p.index());
            let data=fs::read(lab.join(file)).unwrap();
            let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(p,c.profile());
            serve(args,&[("{key}",&|s|c.{call}(s))],start);
        }}
        """)
    marker = '        "compact" => {'
    return change(src, marker, scale.SMALL + "".join(ops) + marker)


def build(jobs):
    export_core(CRATE, core)
    compare.build(CRATE, main_source(), rayon=True, jobs=jobs)


def panels():
    data = {
        g: ["".join(row) for row in headroom.episodes(g, fmt)]
        for g, fmt in NATURAL.items()
    }
    chosen = {g: rows[:32] for g, rows in data.items()}
    rest = [s.encode() for s in data["web"][32:]]
    for size in SIZES:
        n = size * 1024
        # Only the final scalar can be incomplete in a prefix of valid UTF-8.
        subset = [b[:n].decode("utf-8", errors="ignore") for b in rest if len(b) >= n][
            :16
        ]
        assert len(subset) == 16 and all(n - 3 <= len(s.encode()) <= n for s in subset)
        chosen[f"k{size}"] = subset
    assert tuple(chosen) == GROUPS
    assert len({s for rows in chosen.values() for s in rows}) == 192
    return chosen


def prepare(jobs, write):
    family_fit.check()
    assert (CRATE / "src/main.rs").read_text() == main_source()
    data = panels()
    sizes = []
    for g, texts in data.items():
        if write:
            json_out(path(g), texts)
        assert read(path(g)) == texts
        lengths = [len(s.encode()) for s in texts]
        sizes.append(
            {
                "group": g,
                "n": len(texts),
                "min_bytes": min(lengths),
                "median_bytes": median(lengths),
                "max_bytes": max(lengths),
                "grouped": sum(
                    n >= 12 * (4096 if n < 32768 else 8192 if n < 131072 else 16384)
                    for n in lengths
                ),
            }
        )
    strings = [s for entries in data.values() for s in entries]
    edges = np.cumsum([0, *map(len, data.values())])
    natural = {g: next(feedback.inputs(g, k))[1] for g, k in NATURAL.items()}

    def verify(i):
        file = FOLDER / f"{i}.npz"
        if write:
            files = [path(g) for g in GROUPS]
            results = STUDY.predict(files, i)
            assert "edges" not in results and "y" not in results
            results["flag1024"] = pair_check.values(EXE, files, i, "flag1024")
            enc = encoder(i)
            results["y"] = np.array([len(enc(s)) for s in strings], dtype="i8")
            results["edges"] = edges
            np.savez(file, **results)
        with np.load(file) as archive:
            saved = dict(archive)
        np.testing.assert_array_equal(saved["edges"], edges)
        np.testing.assert_array_equal(saved["regular"], saved["y"])
        np.testing.assert_array_equal(
            saved["bytes4"], [(len(s.encode()) + 3) // 4 for s in strings]
        )
        for key, flag in (("sampled", "fallback"), ("sample1024", "flag1024")):
            assert set(saved[flag]) <= {0, 1}
            exact = saved[flag] == 1
            np.testing.assert_array_equal(saved[key][exact], saved["y"][exact])
        for key in ORDERS:
            np.testing.assert_array_equal(saved[key], saved["pair128"])
        for g, fmt in NATURAL.items():
            block = STUDY.answers(i, g)
            original = fixed_transfer.control(g, fmt, i)
            np.testing.assert_array_equal(block["pair128"], original[:32, -1])
            np.testing.assert_array_equal(
                block["y"], natural[g][list(EXACT).index(i), :32, -1]
            )
        print(i, len(strings), "checked histories per method", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(verify, PILOT))
    pin(FOLDER / "manifest.json", signature())
    csv_out("inputs.csv", sizes, OUTPUT)


def signature():
    verify_export()
    pins = read(family_fit.PINS)
    assert all(digest(family_fit.pack(i)) == pins["tables"][str(i)] for i in PILOT)
    return {
        "plan": digest(HERE / "ARRIVAL.md"),
        "script": digest(HERE / "arrival.py"),
        "clock": digest(CACHE / "first_pass.py"),
        "schedule": digest(CACHE / "study.py"),
        "length_batch": LENGTH_BATCH,
        "source": digest(CRATE / "src/main.rs"),
        "binary": digest(EXE),
        "packs": digest(family_fit.PINS),
        "files": {g: digest(path(g)) for g in GROUPS},
        "answers": {str(i): digest(FOLDER / f"{i}.npz") for i in PILOT},
        "profiles": list(PILOT),
        "methods": list(METHODS),
        "gap_ms": GAP_MS,
        "threads": 4,
    }


def measure(report):
    STUDY.run(False, report, signature(), output=OUTPUT, length_batch=LENGTH_BATCH)
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    stage = str((FOLDER / "first").relative_to(LAB))
    total = len(METHODS) * len(PILOT) * len(GROUPS)
    csv_out("guard.csv", [guard(history, times, stage, total)], OUTPUT)
    csv_out("sensitivity.csv", list(sensitivity(stage)), OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "op", choices=("build", "prepare", "check", "measure", "report")
    )
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if args.op == "build":
        build(args.jobs)
    elif args.op in ("prepare", "check"):
        prepare(args.jobs, args.op == "prepare")
    else:
        measure(args.op == "report")
