"""Benchmark all intermediate counts of append-only sessions, starting at empty."""

import argparse
import itertools
import json
import random
import subprocess

from boundary_labels import OUT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest, private_crate, put
from energy_report import errors, timing
from panel_benchmark import paths as previous
from panel_references import model, reference
from profiles import PROFILES, ROOT
from v2_benchmark import LAB, native
from world_benchmark import REPRESENTATIVE, record

DIR = OUT / "stream"
NATIVE = OUT / "stream-native"
REPORT = ROOT / "docs/stream.json"
# Keep the same messages across chunk sizes for the short sessions.
SETS = {
    "scalar": ("512", 1, 24),
    "small": ("512", 16, 24),
    "block": ("512", 128, 24),
    "medium": ("8192", 128, 6),
    "long": ("128000", 4096, 2),
}
OPS = (
    "bytes4",
    "sum",
    "stream_direct",
    "stream_corrected",
    "direct",
    "corrected",
    "tocolo_stream",
    "regular",
    "sampled",
)
JOBS = tuple((g, i) for g in SETS for i in REPRESENTATIVE)


def paths(g):
    return [DIR / f"{g}.json"]


def weights(i):
    family = PROFILES[i][0]
    return {
        kind: digest(OUT / f"command-{kind}-{family}.bin")
        for kind in ("direct", "corrected")
    }


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    light = private_crate(NATIVE, boundary=True, extensions=(("boundary", "stream"),))
    return native(True, folder=NATIVE, light=light, source="stream_bench.rs")


def split(s, width):
    b = s.encode()
    p = 0
    while p < len(b):
        q = min(p + width, len(b))
        while q < len(b) and b[q] & 192 == 128:
            q += 1
        yield b[p:q].decode()
        p = q


def prepare():
    doc = json.loads((ROOT / "docs/energy.json").read_bytes())
    for group, (source, width, count) in SETS.items():
        inputs = previous(source)
        assert doc["groups"][source]["files"] == {p.name: digest(p) for p in inputs}
        assert count % len(inputs) == 0
        result = []
        rng = random.Random("stream-" + source)
        for path in inputs:
            for s in rng.sample(json.loads(path.read_bytes()), count // len(inputs)):
                chunks = list(split(s, width))
                assert s == "".join(chunks)
                assert all(0 < len(t.encode()) <= width + 3 for t in chunks)
                if width == 1:
                    assert chunks == list(s)
                result.append(chunks)
        assert len(result) == count
        put(paths(group)[0], json.dumps(result, ensure_ascii=False).encode())
        print(group, count, sum(map(len, result)), flush=True)


def auditfile(g, i):
    return DIR / f"audit-{g}-{i}.json"


def audit(exe, resume):
    routes = (LAB / "commands10" / "methods.tsv").read_text().splitlines()
    sha = digest(exe)
    for i in REPRESENTATIVE:
        name = model(i)
        implementation, count = reference(i, routes[i].split("\t")[-1])
        manifest = weights(i)
        for group in SETS:
            file = paths(group)[0]
            logs = auditfile(group, i)
            meta = {
                "files": {file.name: digest(file)},
                "executable": sha,
                "tables": manifest,
                "model": name,
                "reference": implementation,
            }
            if resume and logs.exists():
                assert json.loads(logs.read_bytes())["meta"] == meta
                continue
            run = json.loads(
                subprocess.check_output([exe, "exact:" + name, "--audit", file])
            )
            docs = json.loads(file.read_bytes())
            checks = 0
            for parts, updates in zip(docs, run["updates"], strict=True):
                for n, (prefix, results) in enumerate(
                    zip(itertools.accumulate(parts), updates, strict=True)
                ):
                    assert len(results) == len(OPS)
                    assert count(prefix) == results[OPS.index("regular")], (
                        group,
                        name,
                        n,
                    )
                    checks += 1
            print(group, name, implementation, checks, run["state_bytes"], flush=True)
            put(logs, json.dumps({"meta": meta, **run}).encode())


def stats(group, i, exe):
    import numpy as np

    f = paths(group)[0]
    fs = {f.name: digest(f)}
    doc = json.loads(auditfile(group, i).read_bytes())
    meta = doc["meta"]
    manifest = weights(i)
    name = model(i)
    assert meta["executable"] == exe and meta["tables"] == manifest
    assert meta["model"] == name and meta["files"] == fs
    messages = json.loads(f.read_bytes())
    items = doc["updates"]
    assert list(map(len, messages)) == list(map(len, items))
    values = np.asarray([row for a in items for row in a], dtype=np.int64).T
    last = np.asarray([a[-1] for a in items], dtype=np.int64).T
    totals = np.asarray([np.sum(a, axis=0) for a in items]).T
    runs = []
    for j in range(PROCESSES):
        run = json.loads(runfile(group, i, j).read_bytes())
        validate(run, group, "exact:" + name, j, fs, manifest, OPS)
        assert run["executable"] == exe
        for k, op in enumerate(OPS):
            np.testing.assert_array_equal(run["counts"][op], totals[k])
        runs.append(run)
    index = OPS.index("regular")
    whole = last[index]
    actual = values[index]
    metrics = {}
    for k, op in enumerate(OPS):
        v = timing(runs, op, len(actual), int(whole.sum()))
        v.update(errors(actual.tolist(), values[k].tolist()))
        v["final_wape"] = round(
            float(100 * abs(whole - last[k]).sum() / whole.sum()), 4
        )
        v["exact_pct"] = round(float(100 * (actual == values[k]).mean()), 4)
        v["max_miss_tokens"] = int(abs(actual - values[k]).max())
        metrics[op] = v
    return {
        "methods": metrics,
        "state_bytes": doc["state_bytes"],
        "totals": int(whole.sum()),
        "encoder": meta["reference"],
        "updates": len(actual),
    }


def report(check):
    import numpy as np
    from world_report import summary

    exe = digest(NATIVE / "target/release/v2-benchmark")
    result = {
        "reference": BASE,
        "executable": exe,
        "tables": {model(i): weights(i) for i in REPRESENTATIVE},
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
        "groups": {},
    }
    for g, (source, width, _) in SETS.items():
        p = paths(g)[0]
        messages = json.loads(p.read_bytes())
        times = {PROFILES[i][0]: stats(g, i, exe) for i in REPRESENTATIVE}
        data = list(times.values())
        rows = summary(data)
        for op, v in rows.items():

            def median_ratio(unit, op=op, data=data):
                return round(
                    float(
                        np.median(
                            [
                                d["methods"]["tocolo_stream"][unit]
                                / d["methods"][op][unit]
                                for d in data
                            ]
                        )
                    ),
                    3,
                )

            v["speedup_vs_tocolo_stream"] = median_ratio("ns")
            v["energy_ratio_vs_tocolo_stream"] = median_ratio("uJ")
            for key in ("wape", "final_wape", "exact_pct", "within_5_pct_20_plus"):
                v["mean_" + key] = round(
                    float(np.mean([d["methods"][op][key] for d in data])), 4
                )
        result["groups"][g] = {
            "inputs": {p.name: digest(p)},
            "messages": len(messages),
            "source": source,
            "chunk_bytes": width,
            "updates": sum(map(len, messages)),
            "total_bytes": sum(len(s.encode()) for m in messages for s in m),
            "families": times,
            "summary": rows,
        }
        print(
            g,
            [(op, round(v["median_ns"], 2), v["mean_wape"]) for op, v in rows.items()],
        )
    export(REPORT, result, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("prepare", "test", "audit", "measure", "report")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for action in args.actions:
        if action == "prepare":
            prepare()
        elif action == "test":
            build()
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--release",
                    "--offline",
                    "-p",
                    "tocolo-light",
                    "--lib",
                ],
                check=True,
                cwd=NATIVE,
            )
        elif action == "audit":
            audit(build(), args.resume)
        elif action == "measure":
            record(build(), JOBS, args.resume, weights, runfile, paths, lambda g: OPS)
        else:
            report(args.check)
