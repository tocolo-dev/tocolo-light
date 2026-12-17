"""Validate the stride-three runs and retain only aggregate scores and hashes."""

import argparse
import json
import math
import platform
import subprocess
from collections import Counter

from boundary_labels import OUT, RESERVED
from boundary_report import corpus, export, validate
from energy import BASE, MILLIS, MODEL, ROOT, ROUNDS, digest, worker
from energy_report import errors, timing
from profiles import PROFILES
from stride_benchmark import DIR, EXACT, JOBS, OPS, TIMED, build, paths, tables
from v2_benchmark import LAB

REPORT = ROOT / "docs/stride.json"


def reserved():
    labels, lengths, sections, kinds = [], [], {}, []
    sources = {}
    methods = (LAB / "fit/methods.tsv").read_bytes()
    for name, file in zip(RESERVED, paths("reserved", MODEL), strict=True):
        d = LAB / name
        assert (d / "methods.tsv").read_bytes() == methods
        with (d / "texts.jsonl").open() as stream:
            texts = list(map(json.loads, stream))
        assert json.loads(file.read_bytes()) == texts
        groups = json.loads((d / "groups.json").read_bytes())
        start = len(lengths)
        with (d / "labels.tsv").open() as rows:
            for t, line, group in zip(texts, rows, groups, strict=True):
                label = list(map(int, line.split()))
                assert group[0] == name and len(label) == len(PROFILES)
                kinds.append(group[1])
                labels.append(label)
                lengths.append(len(t.encode()))
        sections[name] = slice(start, len(lengths))
        sources[name] = {
            "texts": len(texts),
            "bytes": sum(lengths[start:]),
            "labels_sha256": digest(d / "labels.tsv"),
            "groups_sha256": digest(d / "groups.json"),
        }
    return labels, lengths, sections, kinds, sources


def risks(truth, estimates, kinds):
    by_kind = {}
    errors20 = []
    short = []
    under = 0
    for t, p, kind in zip(truth, estimates, kinds, strict=True):
        d = abs(p - t)
        v = by_kind.setdefault(kind, [0, 0])
        v[0] += d
        v[1] += t
        if t >= 20:
            errors20.append(d / t)
            under += 10 * p < 9 * t
        else:
            short.append(d)
    errors20.sort()
    return {
        "wape_by_kind": {k: round(100 * d / t, 4) for k, (d, t) in by_kind.items()},
        "mae_under_20": round(sum(short) / len(short), 4),
        "p99_pct_20_plus": round(
            100 * errors20[math.ceil(len(errors20) * 0.99) - 1], 3
        ),
        "under_by_over_10_pct_20_plus": round(100 * under / len(errors20), 3),
    }


def read_runs(group, model, count, weights, hashes, labels):
    rows, predictions = {}, {}
    idle = 0
    batch = math.inf
    for runtime, methods in (("native", TIMED), ("node", ("tokenx",))):
        processes = []
        for i in range(count):
            path = DIR / f"{group}-{model}-{runtime}-{i}.json"
            run = json.loads(path.read_bytes())
            validate(run, group, model, i, hashes, weights, methods)
            assert (run["key"] == "node") == (runtime == "node")
            if processes:
                assert run["counts"] == processes[0]["counts"]
            idle = max(idle, run["idle_50ms_nj"])
            batch = min(batch, min(m["wall_ns"] for m in run["measurements"]))
            processes.append(run)
        predictions.update(processes[0]["counts"])
        for op in methods:
            rows[op] = timing(processes, op, len(labels), sum(labels))
    return rows, predictions, idle, round(batch / 1e6, 2)


def measured(group, model, count, data, weights):
    labels, sizes, sections, kinds, _ = data
    index = 0 if model == MODEL else 1
    if group == "reserved":
        hashes = {p.name: digest(p) for p in paths(group, model)}
        truth = [v[index] for v in labels]
    else:
        hashes, sizes, truth, sections = corpus(group, model)
    rows, predictions, idle, batch = read_runs(
        group, model, count, weights, hashes, truth
    )
    assert predictions["regular"] == truth
    if group != "reserved":
        for runtime in ("native", "node"):
            old = OUT / "sampling" / f"{group}-{runtime}-0.json"
            counts = json.loads(old.read_bytes())["counts"]
            for name in counts.keys() & predictions.keys():
                assert predictions[name] == counts[name]
    for op, values in predictions.items():
        if op != "tokenx":
            assert all(min(1, n) <= v <= n for n, v in zip(sizes, values, strict=True))
        r = rows[op]
        r.update(errors(truth, values))
        r["by_source"] = {
            k: errors(truth[s], values[s])["wape"] for k, s in sections.items()
        }
        if group == "reserved":
            r.update(risks(truth, values, kinds))
    return {
        "files": hashes,
        "processes": count,
        "calls": len(truth),
        "bytes": sum(sizes),
        "tokens": sum(truth),
        "at_least_20": sum(t >= 20 for t in truth),
        "max_idle_50ms_nj": idle,
        "min_batch_ms": batch,
        "methods": rows,
    }


def transfer(data, results):
    exe = build()
    labels, sizes, sections, _, _ = data
    files = paths("reserved", MODEL)
    texts = [s for file in files for s in json.loads(file.read_bytes())]
    misses = {k: [0] * len(OPS) for k in sections}
    targets = Counter()
    profiles = {}
    for i in EXACT:
        family, model, _ = PROFILES[i]
        truth = [v[i] for v in labels]
        total = sum(truth)
        with worker(str(exe), files, model) as (_, n, command):
            assert n == len(sizes)
            counts = {k: command(k, 0) for k in OPS}
        if i in (0, 1):
            old = json.loads((DIR / f"reserved-{model}-native-0.json").read_bytes())[
                "counts"
            ]
            assert all(counts[k] == old[k] for k in OPS)
        assert counts["bytes4"] == [(v + 3) // 4 for v in sizes]
        assert counts["chars4"] == [(len(t) + 3) // 4 for t in texts]
        for j, n in enumerate(sizes):
            assert (
                counts["switch512"][j] == counts["balanced" if n <= 512 else "fast"][j]
            )
            if n <= 1536:
                assert counts["stride3"][j] == counts["stride3_small"][j]
        wape = []
        for col, op in enumerate(OPS):
            values = counts[op]
            assert all(min(1, n) <= v <= n for v, n in zip(values, sizes, strict=True))
            delta = [abs(v - t) for v, t in zip(values, truth, strict=True)]
            rate = round(100 * sum(delta) / total, 4)
            if i in (0, 1):
                assert rate == results[f"reserved-{model}"]["methods"][op]["wape"]
            wape.append(rate)
            for name, section in sections.items():
                misses[name][col] += sum(delta[section])
        profiles[family] = {"tokens": total, "wape": wape}
        for name, section in sections.items():
            targets[name] += sum(truth[section])
    total = sum(targets.values())
    overall = [sum(v) for v in zip(*misses.values(), strict=True)]
    return {
        "columns": OPS,
        "tokens": total,
        "profiles": profiles,
        "pooled_wape": [round(100 * d / total, 4) for d in overall],
        "pooled_wape_by_source": {
            k: [round(100 * d / targets[k], 4) for d in v] for k, v in misses.items()
        },
    }


def report():
    if not __debug__:
        raise RuntimeError("Validation checks are required")
    data = reserved()
    weights = {PROFILES[i][0]: tables(PROFILES[i][0]) for i in EXACT}
    groups = {
        f"{group}-{model}": measured(
            group, model, count, data, weights[PROFILES[0 if model == MODEL else 1][0]]
        )
        for group, model, count in JOBS
    }
    return {
        "reference": BASE,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "tokenx": "2.2.1",
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "table_sha256": weights,
        "reserved_sources": data[4],
        "reserved_kinds": Counter(data[3]),
        "groups": groups,
        "reserved_exact": transfer(data, groups),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    export(REPORT, report(), parser.parse_args().check)
