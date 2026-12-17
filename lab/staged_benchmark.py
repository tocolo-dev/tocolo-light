"""Measure JS string staging separately from the Rust UTF-8 estimator."""

import argparse
import json
import shlex
import shutil
import subprocess

from adapter_benchmark import DIR as PREP
from boundary_report import export, validate
from energy import (
    BASE,
    DATA,
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    put,
    worker,
)
from energy_report import errors, load_inputs, timing
from panel_benchmark import path
from panel_benchmark import paths as earlier
from panel_references import CURRENT
from profiles import ROOT
from v2_benchmark import TOKENX_SHA

DIR = PREP / "windows"
PROGRAM = DIR / "staged"
REPORT = ROOT / "docs/staged.json"
UNITS = (512, 1024, 2048, 4096)
OPS = (
    "units4",
    "fast",
    "balanced",
    *(f"units{n}" for n in UNITS),
    "joined",
    "prevalidated",
    "tokenx",
)
TESTS = ("panel", "512", "8192", "32000", "128000", "ascii")


def paths(group):
    return [DIR / "escaped.json"] if group == "ascii" else earlier(group)


def strings(group):
    return [s for p in paths(group) for s in json.loads(p.read_bytes())]


def truth(group, items):
    import tiktoken

    if group == "panel":
        previous = json.loads(path(group, 0, 0).read_bytes())["counts"]["regular"]
    elif group == "ascii":
        assert items == [json.dumps(s, ensure_ascii=True) for s in strings("128000")]
        assert all(t.isascii() for t in items)
        previous = None
    else:
        previous = load_inputs(group)[2]
    tok = tiktoken.encoding_for_model(CURRENT)
    assert tok.name == "o200k_base"
    actual = [len(tok.encode_ordinary(t)) for t in items]
    if previous is not None:
        assert actual == previous
    return actual


def manifest():
    peer = DATA / "tokenx/tokenx.mjs"
    assert digest(peer) == TOKENX_SHA
    return {
        p.name: digest(p)
        for p in (
            peer,
            ROOT / "lab/staged.mjs",
            ROOT / "lab/staged_worker.mjs",
            PREP / "core.wasm",
            PREP / "engine.mjs",
        )
    }


def prepare():
    manifest()
    program = [
        "/usr/bin/env",
        shutil.which("node"),
        str(ROOT / "lab/staged_worker.mjs"),
    ]
    put(PROGRAM, ("#!/bin/sh\nexec " + shlex.join(program) + ' "$@"\n').encode())
    PROGRAM.chmod(0o755)
    ascii_rows = [json.dumps(s, ensure_ascii=True) for s in strings("128000")]
    put(DIR / "escaped.json", json.dumps(ascii_rows).encode())


def phase(i):
    # Integer arithmetic reference, independent of the JS slice operations.
    x = ((i + 1) * 0x9E3779B9) & 0xFFFFFFFF
    y = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    return (((y ^ (y >> 15)) * 0x846CA68B) & 0xFFFFFFFF) >> 16


def sample(text, budget):
    raw = text.encode("utf-16-le")
    n = len(raw) // 2
    if n <= 8192:
        return text, n, n
    k = budget // 128
    spans = []
    for i in range(k):
        a = 128 * i + (n - budget) * ((i << 16) + phase(i)) // (k << 16)
        b = a + 128
        if 0xDC <= raw[a * 2 + 1] <= 0xDF:
            a += 1
        if 0xD8 <= raw[b * 2 - 1] <= 0xDB:
            b -= 1
        spans.append(raw[2 * a : 2 * b].decode("utf-16-le"))
    s = "".join(spans)
    return s, len(s.encode("utf-16-le")) // 2, n


def test():
    docs = ["", "a", "🚀", "1" * 24000, " " * 65535, "a\0b"]
    for count in (
        1,
        2,
        63,
        127,
        128,
        129,
        1024,
        8191,
        8192,
        8193,
        8194,
        9501,
        18000,
        63557,
    ):
        for unit in ("x", "🚀", "a🧑‍🚒x", "🇫🇷7🌙", "字áe\u0301", "a\n. ✅"):
            raw = unit.encode("utf-16-le") * count
            docs.append(raw[: 2 * count].decode("utf-16-le", "ignore"))
    cases = DIR / "edges.json"
    put(cases, json.dumps(docs).encode())
    with worker(str(PROGRAM), [cases], CURRENT) as (_, num, op):
        assert num == len(docs) and op("verify", 0)
        for budget in UNITS:
            checks = op(f"details{budget}", 0)
            desired = [sample(s, budget) for s in docs]
            samples = DIR / "chosen.json"
            put(samples, json.dumps([s for s, _, _ in desired]).encode())
            with worker(str(PROGRAM), [samples], CURRENT) as (_, _, count):
                counts = count("full", 0)
            for row, (s, seen, n), raw in zip(checks, desired, counts, strict=True):
                assert row["sampledUnits"] == seen and row["totalUnits"] == n
                assert row["transferredBytes"] == len(s.encode())
                expected = 0 if n == 0 else (2 * raw * n + seen) // (2 * seen)
                assert row["tokens"] == expected
    print("Verified", len(docs) * len(UNITS), "independently sliced UTF-16 samples")


def runfile(group, index):
    return DIR / f"{group}-{index}.json"


def measure(resume):
    meter_read = meter()
    files = manifest()
    version = subprocess.check_output(["node", "--version"], text=True).strip()
    for index in range(PROCESSES):
        for group in TESTS[index:] + TESTS[:index]:
            dest = runfile(group, index)
            if resume and dest.exists():
                saved = json.loads(dest.read_bytes())
                validate(
                    saved,
                    group,
                    CURRENT,
                    index,
                    {p.name: digest(p) for p in paths(group)},
                    files,
                    OPS,
                )
                assert version == saved["node"]
                continue
            r = observe(
                group,
                str(PROGRAM),
                index,
                meter_read,
                ROUNDS,
                MILLIS,
                paths(group),
                OPS,
                CURRENT,
            )
            r["tables"] = files
            r["node"] = version
            put(dest, json.dumps(r).encode())
    assert files == manifest()


def report(check):
    assets = manifest()
    version = subprocess.check_output(["node", "--version"], text=True).strip()
    out = {
        "reference": BASE,
        "node": version,
        "model": CURRENT,
        "programs": assets,
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
        "groups": {},
    }
    for group in TESTS:
        files = {p.name: digest(p) for p in paths(group)}
        data = strings(group)
        actual = truth(group, data)
        runs = []
        for idx in range(PROCESSES):
            run = json.loads(runfile(group, idx).read_bytes())
            validate(run, group, CURRENT, idx, files, assets, OPS)
            assert run["node"] == version
            if runs:
                assert runs[0]["counts"] == run["counts"]
            runs.append(run)
        counts = runs[0]["counts"]
        assert counts["units2048"] == counts["prevalidated"] == counts["joined"]
        assert counts["units4"] == [(len(s.encode("utf-16-le")) + 7) // 8 for s in data]
        if group in ("panel", "128000"):
            native = json.loads(path(group, 0, 0).read_bytes())["counts"]
            assert (
                counts["fast"] == native["fast"]
                and counts["balanced"] == native["balanced"]
            )
        nbytes = sum(len(s.encode()) for s in data)
        info = {}
        for budget in UNITS:
            samples = [sample(s, budget) for s in data]
            selected = [len(t.encode()) for t, _, _ in samples]
            info[str(budget)] = {
                "sampled_calls": sum(k < n for _, k, n in samples),
                "bytes": sum(selected),
                "max_bytes": max(selected),
                "fraction_of_all_bytes": round(sum(selected) / nbytes, 7),
            }
        methods = {}
        for op in OPS:
            metrics = timing(runs, op, len(data), sum(actual))
            metrics.update(errors(actual, counts[op]))
            methods[op] = metrics
        print(
            group,
            len(data),
            *(f"{op} {m['ns']:.1f}/{m['wape']:.2f}" for op, m in methods.items()),
            flush=True,
        )
        out["groups"][group] = {
            "documents": len(data),
            "files": files,
            "bytes": nbytes,
            "reference_tokens": sum(actual),
            "transfer": info,
            "methods": methods,
        }
    export(REPORT, out, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("test", "measure", "report"))
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for key in args.actions:
        if key in ("test", "measure"):
            prepare()
        if key == "test":
            test()
        elif key == "measure":
            measure(args.resume)
        else:
            report(args.check)
