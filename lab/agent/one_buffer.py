"""Verify the one-buffer variant in two private, reproducible copies of Pair128."""

import argparse
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import numpy as np
import pair_check
import recheck
import recheck_results
import staging
from adapt_inputs import read
from application import GAP_MS
from build import OUT, PROJECT, control, digest, put
from cache_lab import LAB, PILOT, csv_out, json_out
from confirm_build import change
from first_pass import meter, once
from guard_report import guard
from isolated import SingleGate
from labels import EXACT
from quiet import trace
from residual_cases import pin
from traces import HERE, REPORT, ROOT

PLAN = HERE / "ONE_BUFFER.md"
PRIOR = "479f0eb47aafc42d77ee1549c83b110e7461e4ec"
CRATE = LAB / "one-buffer"
EXE = CRATE / "target/release/cascade"
WORK = ROOT / "one-buffer"
META = WORK / "inputs.json"
REPORT_DIR = REPORT / "one-buffer"
SOURCE = "src/v3/segmented.rs"


def candidate(data):
    start = data.index("        let mut sum = 0;", data.index("fn paired_samples("))
    end = data.index("            for row in &keys", start)
    return (
        data[:start]
        + """        let mut sum = 0;
        let mut keys = [[0u8; BLOCK + 4]; GROUP];
        for start in (0..count).step_by(GROUP) {
            for (j, row) in keys.iter_mut().enumerate() {
                let i = start + j;
                // Twice the unused pair count fits in the input length.
                // Clearing the low bit gives 2 * floor(fraction * slack).
                let extra = paired_offset(2 * slack, i, count) & !1;
                let at = BLOCK * i + extra + 1;
                *row = *b[at..].first_chunk().unwrap();
            }
"""
        + data[end:]
    )


def build():
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "--name-only", "-r", PRIOR, "--", "build.rs", "src"],
            cwd=PROJECT,
        )
        .decode()
        .splitlines()
    )
    for name in names:
        old = control(name, PRIOR)
        put(CRATE / "prior" / name, old)
        new = candidate(old.decode()).encode() if name == SOURCE else old
        put(CRATE / "core" / name, new)
    cargo = control("Cargo.toml", PRIOR).decode().split("[workspace]")[0]
    put(
        CRATE / "prior/Cargo.toml",
        cargo.replace('name = "tocolo-light"', 'name = "before-light"').encode(),
    )
    put(CRATE / "core/Cargo.toml", cargo.encode())
    put(
        CRATE / "Cargo.toml",
        change(recheck.MANIFEST, 'path="../../../.."', 'path="core"').encode(),
    )
    put(CRATE / "Cargo.lock", (HERE / "staging.lock").read_bytes())
    put(CRATE / "src/main.rs", staging.main_source().encode())
    lib = [
        "-p",
        "tocolo-light",
        "--lib",
        "--no-default-features",
        "--features",
        "experimental",
    ]
    for op, flags in (
        ("clippy", [*lib, "--", "-Dwarnings"]),
        ("test", lib),
        ("build", ["--bin", "cascade"]),
    ):
        subprocess.run(
            ["cargo", op, "--release", "--offline", "--locked", *flags],
            cwd=CRATE,
            check=True,
        )


def signature():
    assert (CRATE / "core" / SOURCE).read_text() == candidate(
        control(SOURCE, PRIOR).decode()
    )
    assert (CRATE / "prior" / SOURCE).read_bytes() == control(SOURCE, PRIOR)
    assert (CRATE / "src/main.rs").read_text() == staging.main_source()
    old = read(recheck.META)
    assert all(digest(recheck.file(g)) == v for g, v in old["inputs"].items())
    assert all(digest(recheck.expected(i)) == old["expected"][str(i)] for i in EXACT)
    assert all(
        digest(recheck.family_fit.pack(i)) == old["tables"][str(i)] for i in EXACT
    )
    return {
        "plan": digest(PLAN),
        "prior": PRIOR,
        "recheck": digest(recheck.META),
        "program": digest(EXE),
        "source": digest(CRATE / "core" / SOURCE),
        "driver": digest(HERE / "one_buffer.py"),
        "gap": GAP_MS,
    }


def prepare(jobs):
    build()
    inputs = (*recheck.GROUPS, "stress")

    def verify(i):
        x = pair_check.values(EXE, [recheck.file(g) for g in inputs], i, "check")
        expected = read(recheck.expected(i))
        np.testing.assert_array_equal(x, np.concatenate([expected[g] for g in inputs]))
        return {"profile": i, "equal": len(x), "expected": digest(recheck.expected(i))}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(verify, EXACT))
    assert sum(r["equal"] for r in rows) == 27911
    csv_out("parity.csv", rows, REPORT_DIR)
    pin(META, signature())


def summarize(grouped):
    cost = recheck_results.detailed(grouped)
    output = []
    for name, groups in recheck_results.CLASSES.items():
        r = {"class": name}
        for stage in ("first", "reuse", "pressure"):
            for field in ("ns", "cycles", "energy_nj", "instructions"):
                cells = [
                    x
                    for x in cost
                    if x["group"] in groups
                    and x["phase"] == stage
                    and x["metric"] == field
                ]
                assert len(cells) == len(groups) * len(PILOT)
                key = stage + "_" + field
                v = [x["ratio"] for x in cells]
                r[key] = round(median(v), 8)
                if key == "first_ns":
                    r.update(
                        wins=sum(t < 1 for t in v),
                        pairs=len(v),
                        slowest=max(v),
                        pooled=median(x["pooled"] for x in cells),
                    )
        win = (
            (r["first_ns"] <= 0.95 and r["wins"] * 4 >= r["pairs"] * 3)
            if name in ("search", "wide")
            else r["first_ns"] <= 1.05
        )
        r.update(passed=int(win), energy_flag=int(r["first_energy_nj"] > 1.1))
        print(name, r["wins"], r["pairs"], r["first_ns"], r["first_energy_nj"], win)
        output.append(r)
    csv_out("summary.csv", output, REPORT_DIR)
    csv_out("cost.csv", cost, REPORT_DIR)


def run(report):
    assert read(META) == signature()
    monitor = OUT / (os.environ["MONITOR"] + ".jsonl")
    if not report:
        gate = SingleGate(monitor)
        clock = meter()
    grouped = defaultdict(list)
    y = {i: read(recheck.expected(i)) for i in PILOT}
    stamp = digest(META)
    for old, job in recheck.plan("first"):
        path = WORK / "runs" / old.name
        job["manifest"] = stamp
        g, i = job["group"], job["profile"]
        if not path.exists():
            assert not report
            value = gate.run(
                lambda g=g, i=i, job=job: once(
                    [recheck.file(g)],
                    i,
                    job["order"],
                    dict.fromkeys(("y", *job["order"]), y[i][g]),
                    clock,
                    EXE,
                    gap_ms=GAP_MS,
                )
            )
            json_out(path, dict(job=job, **value))
            print("accepted", g, i, job["index"], flush=True)
        item = read(path)
        assert (
            item["job"] == job
            and list(item["results"]) == job["order"]
            and item["n"] == len(y[i][g])
        )
        grouped[g, i].append(item)
    h = trace(monitor)
    csv_out(
        "guard.csv",
        [guard(h, [x[0] for x in h], str((WORK / "runs").relative_to(LAB)), 896)],
        REPORT_DIR,
    )
    summarize(grouped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "measure", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "prepare":
        prepare(args.jobs)
    else:
        run(args.op == "report")
