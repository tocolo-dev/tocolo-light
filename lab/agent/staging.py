"""Repeat the linked read test for SCALED.md. See 98ae655 for STAGED.md."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import family_fit
import fixed_transfer
import headroom
import numpy as np
import pair_check
import scale
from adapt_inputs import read
from application import GAP_MS
from build import OUT, PROJECT, control, digest, put
from cache_lab import HERE as CACHE
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter, once
from guard_report import guard
from isolated import SingleGate
from labels import EXACT
from quiet import trace
from residual_cases import pin
from traces import HERE, REPORT, ROOT

PRIOR = "b5f41befe0d8e301f8a27d026a8d1f3e41d4eaa0"
FOLDER = ROOT / "scaled"
CRATE = LAB / "scaled-worker"
EXE = CRATE / "target/release/cascade"
OUTPUT = REPORT / "scaled"
NATURAL = {
    "coding": ("coding", "records", 64),
    "search": ("web", "records", 96),
    "literal": ("web", "plain", 64),
}
SMALL = ("size256", "size4096", "size16384", "size65536")
CUTS = (48, 56, 72, 88, 104, 224, 288)
GROUPS = (*NATURAL, *SMALL, *(f"k{n}" for n in CUTS))
ROTATIONS = 16
METHODS = ("before", "after")


def file(g):
    return scale.path(g) if g in SMALL else FOLDER / "cases" / f"{g}.json"


def main_source():
    linked = (HERE / "staging.rs").read_text()
    worker = (CACHE / "compare.rs").read_text()
    common = worker[worker.index("type Op") : worker.index("fn main()")]
    return linked.replace(
        "// The build inserts batch, pressure, burst and serve from the timing harness.",
        common,
    )


def build():
    # A different package name permits both path dependencies in one lockfile.
    manifest = control("Cargo.toml", PRIOR).decode().split("[workspace]")[0]
    put(
        CRATE / "prior/Cargo.toml",
        manifest.replace('name = "tocolo-light"', 'name = "before-light"').encode(),
    )
    paths = (
        subprocess.check_output(
            ["git", "ls-tree", "--name-only", "-r", PRIOR, "--", "build.rs", "src"],
            cwd=PROJECT,
        )
        .decode()
        .splitlines()
    )
    for path in paths:
        put(CRATE / "prior" / path, control(path, PRIOR))
    put(CRATE / "src/main.rs", main_source().encode())
    manifest = """[workspace]
[package]
name = "cascade"
edition = "2024"
version = "0.0.0"
publish = false
[dependencies]
light = { package="tocolo-light", path="../../../..", default-features=false, features=["experimental"] }
prior = { package="before-light", path="prior", default-features=false, features=["experimental"] }
serde_json="1"
[profile.release]
lto="thin"
strip="symbols"
"""
    put(CRATE / "Cargo.toml", manifest.encode())
    lock = HERE / "staging.lock"
    if not lock.exists():
        subprocess.run(
            ["cargo", "generate-lockfile", "--offline"], cwd=CRATE, check=True
        )
        put(lock, (CRATE / "Cargo.lock").read_bytes())
    else:
        put(CRATE / "Cargo.lock", lock.read_bytes())
    flags = ["--offline", "--locked", "--release"]
    subprocess.run(
        ["cargo", "clippy", *flags, "--", "-D", "warnings"], cwd=CRATE, check=True
    )
    subprocess.run(["cargo", "build", *flags], cwd=CRATE, check=True)


def boundary_texts():
    for n in (4104, 32768, 98304, 131072, 196608, 262144, 524288):
        for delta in (-2, -1, 0, 1, 2):
            length = n + delta
            yield "7" * length
            yield (
                ("🤔文字xß" * (length // 10 + 1))
                .encode()[:length]
                .decode("utf8", "ignore")
            )
            yield ("..." + "a1b2 30!\n" * (length // 9 + 1))[:length]


def prepare(jobs, write):
    family_fit.check()
    assert (CRATE / "src/main.rs").read_text() == main_source()
    if write:
        for g, (panel, fmt, first) in NATURAL.items():
            data = headroom.episodes(panel, fmt)[first : first + 32]
            json_out(file(g), ["".join(row) for row in data])
        reserve = [
            "".join(r).encode() for r in headroom.episodes("web2", "records")[96:]
        ]
        assert len(reserve) == 32
        for size in CUTS:
            n = size * 1024
            slices = [b[:n].decode("utf8", "ignore") for b in reserve if len(b) >= n][
                :12
            ]
            assert len(slices) == 12 and all(
                n - 3 <= len(s.encode()) <= n for s in slices
            )
            json_out(file(f"k{size}"), slices)
        json_out(file("stress"), list(boundary_texts()))
    groups = (*GROUPS, "stress")
    groups_n = [len(read(file(g))) for g in groups]
    edges = np.cumsum([0, *groups_n])
    assert read(file("stress")) == list(boundary_texts())

    def verify(i):
        dest = FOLDER / f"expected-{i}.json"
        checks = pair_check.values(EXE, [file(g) for g in groups], i, "check")
        counts = {
            g: checks[a:b].tolist()
            for g, a, b in zip(groups, edges[:-1], edges[1:], strict=True)
        }
        if write:
            json_out(dest, counts)
        expected = read(dest)
        assert counts == expected
        assert all(len(expected[g]) == n for g, n in zip(groups, groups_n, strict=True))
        for g, (panel, fmt, first) in NATURAL.items():
            old = fixed_transfer.control(panel, fmt, i)
            np.testing.assert_array_equal(expected[g], old[first : first + 32, -1])
        return {
            "profile": i,
            "natural": sum(groups_n[:3]),
            "controls": sum(groups_n[3:-1]),
            "stress": groups_n[-1],
            "equal": int(edges[-1]),
            "counts": digest(dest),
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        checks = list(pool.map(verify, EXACT))
    pin(FOLDER / "manifest.json", signature())
    csv_out("parity.csv", checks, OUTPUT)
    print(sum(r["equal"] for r in checks), "matching comparisons")


def signature():
    return {
        "prior": PRIOR,
        "plan": digest(HERE / "SCALED.md"),
        "criteria": digest(HERE / "STAGED.md"),
        "driver": digest(HERE / "staging.py"),
        "clock": digest(CACHE / "first_pass.py"),
        "source": digest(CRATE / "src/main.rs"),
        "binary": digest(EXE),
        "lock": digest(HERE / "staging.lock"),
        "rust": digest(PROJECT / "src/v3/segmented.rs"),
        "pair": digest(PROJECT / "src/v3/pair128.rs"),
        "tables": digest(family_fit.PINS),
        "inputs": {g: digest(file(g)) for g in (*GROUPS, "stress")},
        "counts": {str(i): digest(FOLDER / f"expected-{i}.json") for i in EXACT},
        "gap_ms": GAP_MS,
        "rotations": ROTATIONS,
    }


def summary(group, i, trials, n):
    quiet = [t for t in trials if t["load"]["during"]["background_peak"] <= 0.10]
    row = {
        "group": group,
        "profile": i,
        "n": n,
        "rotations": len(trials),
        "quiet": len(quiet),
    }
    for method in METHODS:
        values = [r["results"][method] for r in trials]
        for phase in ("first", "pressure", "reuse"):
            for field in ("ns", "energy_nj", "cpu_ns", "instructions", "cycles"):
                row[f"{method}_{phase}_{field}"] = round(
                    median(t[phase][field] for t in values), 6
                )
        for field in ("setup_ns", "second_ns", "third_ns"):
            row[f"{method}_{field}"] = round(median(t[field] for t in values), 6)
        row[f"{method}_noop_nj"] = round(
            median(t["ipc"]["energy_nj"] for t in values), 6
        )
        row[f"{method}_quiet_ns"] = (
            round(median(t["results"][method]["first"]["ns"] for t in quiet), 6)
            if len(quiet) >= 3
            else ""
        )
    return row


def measure(report):
    spec = signature()
    manifest = FOLDER / "manifest.json"
    assert read(manifest) == spec
    if not report:
        clock = meter()
        gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    pairs = [(g, i) for g in GROUPS for i in PILOT]
    values = {i: read(FOLDER / f"expected-{i}.json") for i in PILOT}
    matched = {p: [] for p in pairs}
    for idx in range(ROTATIONS):
        offset = 5 * idx % len(pairs)
        for g, i in pairs[offset:] + pairs[:offset]:
            order = list(METHODS)
            if (idx + PILOT.index(i)) % 2:
                order.reverse()
            job = {
                "index": idx,
                "profile": i,
                "group": g,
                "order": order,
                "manifest": digest(manifest),
            }
            destination = FOLDER / "first" / f"{g}-{i}-{idx}.json"
            if not destination.exists():
                assert not report
                expected = {m: values[i][g] for m in ("y", *METHODS)}
                result = gate.run(
                    lambda g=g, i=i, order=order, expected=expected: once(
                        [file(g)], i, order, expected, clock, EXE, gap_ms=GAP_MS
                    )
                )
                json_out(destination, {"job": job, **result})
                print("accepted", g, i, idx, flush=True)
            trial = read(destination)
            assert trial["job"] == job and list(trial["results"]) == order
            assert trial["n"] == len(values[i][g])
            for r in trial["results"].values():
                assert r["first"]["reps"] == r["pressure"]["reps"] == 1
            matched[g, i].append(trial)
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    stage = str((FOLDER / "first").relative_to(LAB))
    csv_out("guard.csv", [guard(history, times, stage, len(pairs) * ROTATIONS)], OUTPUT)
    csv_out(
        "times.csv",
        [summary(g, i, matched[g, i], len(values[i][g])) for g, i in pairs],
        OUTPUT,
    )
    order_rows = []
    for (g, i), trials in matched.items():
        for first in METHODS:
            subset = [t for t in trials if t["job"]["order"][0] == first]
            assert len(subset) == ROTATIONS // 2
            row = {"group": g, "profile": i, "first": first, "rotations": len(subset)}
            for method in METHODS:
                for field in ("ns", "energy_nj"):
                    row[f"{method}_{field}"] = round(
                        median(t["results"][method]["first"][field] for t in subset), 6
                    )
            order_rows.append(row)
    csv_out("order.csv", order_rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "prepare", "check", "measure", "report"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if a.op == "build":
        build()
    elif a.op in ("prepare", "check"):
        prepare(a.jobs, a.op == "prepare")
    else:
        measure(a.op == "report")
