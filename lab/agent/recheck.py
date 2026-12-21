"""Compare the two linked Pair128 implementations under RECHECK.md."""

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import energy
import family_fit
import fixed_transfer
import headroom
import numpy as np
import pair_check
import recheck_cases as cases
import scale
import staging
from adapt_inputs import read
from application import GAP_MS
from build import OUT, PROJECT, control, digest, put
from cache_lab import HERE as CACHE
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter, once
from isolated import SingleGate
from labels import EXACT, model
from residual_cases import pin
from staging import CUTS, GROUPS, METHODS, NATURAL, ROTATIONS, SMALL
from traces import HERE, REPORT

PRIOR = "7317016f35922184c1af1e40c0cb333164b133fe"
NEXT = "8995699480ebf638653174699c6aa056c333e2fc"
CRATE = LAB / "recheck-worker"
EXE = CRATE / "target/release/cascade"
BASE = cases.BASE / "speed"
META = BASE / "manifest.json"
OUTPUT = REPORT / "recheck"
PHASES = {"first": ROTATIONS, "idle": 8, "pressure": 8}
MANIFEST = """[workspace]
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


def build():
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "--name-only", "-r", PRIOR, "--", "build.rs", "src"],
            cwd=PROJECT,
        )
        .decode()
        .splitlines()
    )
    for path in names:
        src = control(path, PRIOR)
        put(CRATE / "prior" / path, src)
        selected = control(path, NEXT) if path == "src/v3/segmented.rs" else src
        assert (PROJECT / path).read_bytes() == selected, path
    manifest = control("Cargo.toml", PRIOR).decode().split("[workspace]")[0]
    assert (PROJECT / "Cargo.toml").read_text().split("[workspace]")[0] == manifest
    put(
        CRATE / "prior/Cargo.toml",
        manifest.replace('name = "tocolo-light"', 'name = "before-light"').encode(),
    )
    put(CRATE / "Cargo.toml", MANIFEST.encode())
    put(CRATE / "Cargo.lock", (HERE / "staging.lock").read_bytes())
    put(CRATE / "src/main.rs", staging.main_source().encode())
    for cmd in ("clippy", "build"):
        flags = ["--release", "--offline", "--locked"]
        if cmd == "clippy":
            flags.extend(["--", "-D", "warnings"])
        subprocess.run(["cargo", cmd, *flags], check=True, cwd=CRATE)


def file(g):
    if g in SMALL:
        return scale.path(g)
    return BASE / "cases" / (g + ".json")


def write_inputs():
    for g in SMALL:
        assert digest(file(g)) == scale.SYNTHETIC[g]
    code = headroom.episodes("coding", "records")[96:]
    json_out(file("coding"), ["".join(x) for x in code])
    web = cases.episodes("timing", "records")
    literal = cases.episodes("timing", "plain")
    json_out(file("search"), ["".join(x) for x in web[:32]])
    json_out(file("literal"), ["".join(x) for x in literal[32:64]])
    parts = ["".join(x).encode() for x in web[64:]]
    for kb in CUTS:
        n = kb * 1024
        docs = [s[:n].decode("utf8", "ignore") for s in parts if len(s) >= n][:12]
        assert docs and all(n - 3 <= len(s.encode()) <= n for s in docs)
        json_out(file(f"k{kb}"), docs)
    json_out(file("stress"), list(staging.boundary_texts()))


def expected(i):
    return BASE / f"expected-{i}.json"


def prepare(jobs, write):
    family_fit.check()
    if write:
        write_inputs()
    groups = (*GROUPS, "stress")
    n = [len(read(file(g))) for g in groups]
    assert n[:3] == [32, 32, 32]
    edges = np.cumsum([0, *n])

    def check(i):
        x = pair_check.values(EXE, [file(g) for g in groups], i, "check")
        saved = fixed_transfer.control("coding", "records", i)
        np.testing.assert_array_equal(x[:32], saved[96:, -1])
        data = {
            g: x[l:r].tolist()
            for g, l, r in zip(groups, edges[:-1], edges[1:], strict=True)
        }
        if write:
            json_out(expected(i), data)
        assert data == read(expected(i))
        return {
            "profile": i,
            "natural": sum(n[:3]),
            "controls": sum(n[3:-1]),
            "stress": n[-1],
            "equal": len(x),
            "counts": digest(expected(i)),
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(check, EXACT))
    pin(META, signature())
    csv_out("parity.csv", rows, OUTPUT)
    print(sum(r["equal"] for r in rows), "matching counts and metadata")


def signature():
    assert (CRATE / "src/main.rs").read_text() == staging.main_source()
    assert (CRATE / "Cargo.toml").read_text() == MANIFEST
    assert digest(CRATE / "Cargo.lock") == digest(HERE / "staging.lock")
    assert (PROJECT / "src/v3/segmented.rs").read_bytes() == control(
        "src/v3/segmented.rs", NEXT
    )
    tables = {str(i): digest(family_fit.pack(i)) for i in EXACT}
    assert read(family_fit.PINS)["tables"] == tables
    return {
        "baseline": PRIOR,
        "candidate": NEXT,
        "plan": digest(cases.PLAN),
        "cases": digest(cases.META),
        "tables": tables,
        "clock": digest(CACHE / "first_pass.py"),
        "source": digest(CRATE / "src/main.rs"),
        "driver": digest(HERE / "recheck.py"),
        "lock": digest(HERE / "staging.lock"),
        "binary": digest(EXE),
        "inputs": {g: digest(file(g)) for g in (*GROUPS, "stress")},
        "expected": {str(i): digest(expected(i)) for i in EXACT},
        "phases": PHASES,
        "gap_ms": GAP_MS,
    }


def plan(phase):
    pairs = [(g, i) for g in (GROUPS if phase == "first" else NATURAL) for i in PILOT]
    spec = digest(META)
    for index in range(PHASES[phase]):
        offset = 5 * index % len(pairs)
        for g, i in pairs[offset:] + pairs[:offset]:
            order = list(METHODS)
            if (index + PILOT.index(i)) % 2:
                order.reverse()
            yield (
                BASE / phase / f"{g}-{i}-{index}.json",
                {
                    "phase": phase,
                    "group": g,
                    "profile": i,
                    "index": index,
                    "order": order,
                    "manifest": spec,
                },
            )


def trial(job, answers, read_counters):
    g, i, order = job["group"], job["profile"], job["order"]
    y = answers[i][g]
    if job["phase"] == "first":
        return once(
            [file(g)],
            i,
            order,
            dict.fromkeys(("y", *order), y),
            read_counters,
            EXE,
            gap_ms=GAP_MS,
        )
    mib = 32 if job["phase"] == "pressure" else 0
    results = {}
    for method in order:
        time.sleep(GAP_MS / 1000)
        with energy.worker(str(EXE), [file(g)], method + ":" + model(i)) as (_, n, cmd):
            assert n == len(y)
            v = cmd("burst", 256 + mib)
            assert len(v) == n and min(v) > 0
            np.testing.assert_array_equal(cmd(method, 0), y)
            results[method] = v
    return {"n": len(y), "results": results}


def measure():
    assert read(META) == signature()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    read_counters = meter()
    answers = {i: read(expected(i)) for i in PILOT}
    for phase in PHASES:
        for path, job in plan(phase):
            if not path.exists():
                result = gate.run(lambda job=job: trial(job, answers, read_counters))
                json_out(path, dict(job=job, **result))
                print(
                    "accepted",
                    phase,
                    job["group"],
                    job["profile"],
                    job["index"],
                    flush=True,
                )
            assert read(path)["job"] == job


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "prepare", "check", "measure"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if a.op == "build":
        build()
    elif a.op == "measure":
        measure()
    else:
        prepare(a.jobs, a.op == "prepare")
