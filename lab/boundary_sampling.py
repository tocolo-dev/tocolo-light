"""Change the sampled positions while holding the scorer and weights fixed."""

import argparse
import json
import platform
import subprocess

from boundary_benchmark import build, files, tables
from boundary_labels import OUT
from boundary_report import corpus, export, validate
from energy import (
    BASE,
    MILLIS,
    MODEL,
    PROCESSES,
    ROOT,
    ROUNDS,
    digest,
    meter,
    observe,
)
from energy import GROUPS as ENERGY_GROUPS
from energy import OUT as ENERGY_DIR
from energy_report import errors, timing
from tocolo_cost import read
from v2_benchmark import inputs

DIR = OUT / "sampling"
REPORT = ROOT / "docs/boundary-sampling.json"
GROUPS = ("new", "mix", "long", "512", "8192", "32000", "128000")
# The first three processes showed more dispersion on the two short-text
# mixtures. Retain every measurement and extend those mixtures to seven.
PASSES = {g: PROCESSES + (4 if g in ("new", "mix") else 0) for g in GROUPS}
CONTROL = ("fast", "balanced", "direct8", "corrected8")
METHODS = CONTROL + (
    "direct2k",
    "direct_auto",
    "corrected2k",
    "corrected4k",
    "corrected8k",
    "corrected_auto",
    "bytes4",
    "chars4",
    "switch512",
    "regular",
    "sampled",
)


def paths(group):
    return list(inputs(("long",))) if group == "long" else files(group, MODEL)


def dataset(group):
    if group != "long":
        return corpus(group, MODEL)
    texts, y = read("long")
    (path,) = paths(group)
    assert texts == json.loads(path.read_bytes())
    sizes = [len(t.encode()) for t in texts]
    return {path.name: digest(path)}, sizes, [v[0] for v in y], {}


def measure(start=0):
    exe = build()
    DIR.mkdir(parents=True, exist_ok=True)
    hashes = tables()
    sample = meter()
    for index in range(start, max(PASSES.values())):
        for group in GROUPS[index:] + GROUPS[:index]:
            if index >= PASSES[group]:
                continue
            jobs = [(str(exe), METHODS, "native"), ("node", ("tokenx",), "node")]
            if index % 2:
                jobs.reverse()
            for key, methods, name in jobs:
                data = observe(
                    group, key, index, sample, ROUNDS, MILLIS, paths(group), methods
                )
                data["tables"] = hashes
                (DIR / f"{group}-{name}-{index}.json").write_text(json.dumps(data))
    if tables() != hashes:
        raise ValueError("Weights changed while measuring")


def summarize(group, hashes):
    files, sizes, labels, sections = dataset(group)
    runs = []
    counts = {}
    rows = {}
    for key, methods in [("native", METHODS), ("node", ("tokenx",))]:
        processes = []
        for index in range(PASSES[group]):
            run = json.loads((DIR / f"{group}-{key}-{index}.json").read_bytes())
            validate(run, group, MODEL, index, files, hashes, methods)
            assert (run["key"] == "node") == (key == "node")
            if processes:
                assert processes[0]["counts"] == run["counts"]
            processes.append(run)
        runs.extend(processes)
        counts.update(processes[0]["counts"])
        for op in methods:
            rows[op] = timing(processes, op, len(labels), sum(labels))
    assert counts["regular"] == labels
    assert counts["chars4"] == [
        (len(s) + 3) // 4
        for path in paths(group)
        for s in json.loads(path.read_bytes())
    ]
    if group in ENERGY_GROUPS:
        for runtime in ("parallel", "node"):
            old = ENERGY_DIR / "measure" / f"{group}-{runtime}-0.json"
            earlier = json.loads(old.read_bytes())["counts"]
            for key in counts.keys() & earlier.keys():
                assert counts[key] == earlier[key]
    if group != "long":
        control = OUT / "measure" / f"{group}-{MODEL}-0.json"
        old = json.loads(control.read_bytes())["counts"]
        for key in CONTROL:
            assert counts[key] == old[key]
    for index, n in enumerate(sizes):
        assert (
            counts["switch512"][index]
            == counts["balanced" if n <= 512 else "fast"][index]
        )
        assert counts["bytes4"][index] == (n + 3) // 4
        # A budget only affects sampled inputs. All variants must agree
        # when they visit the same positions.
        if n <= 2048:
            assert counts["direct2k"][index] == counts["direct8"][index]
            assert counts["corrected2k"][index] == counts["corrected8"][index]
        if n <= 4096:
            assert counts["direct_auto"][index] == counts["direct8"][index]
            for op in ("corrected4k", "corrected8k", "corrected_auto"):
                assert counts[op][index] == counts["corrected8"][index]
    for op, row in rows.items():
        v = counts[op]
        if op != "tokenx":
            assert all(min(1, n) <= x <= n for n, x in zip(sizes, v, strict=True))
        row.update(errors(labels, v))
        row["by_source"] = {
            name: errors(labels[part], v[part])["wape"]
            for name, part in sections.items()
        }
    return {
        "files": files,
        "calls": len(labels),
        "tokens": sum(labels),
        "bytes": sum(sizes),
        "max_idle_50ms_nj": max(r["idle_50ms_nj"] for r in runs),
        "min_batch_ms": round(
            min(b["wall_ns"] for r in runs for b in r["measurements"]) / 1e6, 2
        ),
        "methods": rows,
    }


def report(check):
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    weights = tables()
    data = {
        "reference": BASE,
        "model": MODEL,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "tokenx": "2.2.1",
        "processes_by_group": PASSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "table_sha256": weights,
        "groups": {group: summarize(group, weights) for group in GROUPS},
    }
    export(REPORT, data, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("measure", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for task in args.tasks:
        if task == "measure":
            measure()
        else:
            report(args.check)
