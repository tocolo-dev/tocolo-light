"""Verify the metered runs, retain process medians and paired errors only."""

import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from statistics import median

from energy import (
    BASE,
    FIELDS,
    GROUPS,
    MILLIS,
    MODEL,
    OUT,
    PROCESSES,
    PUBLIC,
    REFERENCE,
    ROOT,
    ROUNDS,
    TRIALS,
    digest,
    inputs,
    operations,
)
from v2_benchmark import BENCH, LAB

REPORT = ROOT / "docs/energy.json"
KEYS = ("parallel", "serial", "node")


def load_inputs(group):
    files = list(inputs(GROUPS[group]))
    inputs_hashes = {p.name: digest(p) for p in files}
    lengths = []
    reference = []
    sections = {}
    for file in files:
        start = len(reference)
        texts = json.loads(file.read_bytes())
        if group == "mix":
            d = LAB / file.stem
            with (d / "texts.jsonl").open() as lines:
                assert texts == list(map(json.loads, lines))
            with (d / "labels.tsv").open() as lines:
                labels = [int(line.split()[0]) for line in lines]
        else:
            labels = json.loads(file.with_suffix(".counts").read_text())
        assert len(labels) == len(texts) > 0
        lengths.extend(len(t.encode()) for t in texts)
        reference.extend(labels)
        sections[file.stem] = slice(start, len(reference))
    return inputs_hashes, lengths, reference, sections


def errors(truth, estimates):
    assert len(truth) == len(estimates)
    diff = [est - ref for est, ref in zip(estimates, truth, strict=True)]
    total = sum(truth)
    larger = sorted(abs(d) / t for d, t in zip(diff, truth) if t >= 20)
    return {
        "wape": round(100 * sum(map(abs, diff)) / total, 4),
        "bias_pct": round(100 * sum(diff) / total, 4),
        "within_5_pct_20_plus": round(
            100 * sum(r <= 0.05 for r in larger) / len(larger), 3
        ),
        "p90_pct_20_plus": round(100 * larger[math.ceil(len(larger) * 0.9) - 1], 3),
        "worst_abs_tokens": max(map(abs, diff)),
    }


def timing(processes, op, size, total):
    results = []
    for run in processes:
        batches = [b for b in run["measurements"] if b["op"] == op]
        assert sorted(b["trial"] for b in batches) == list(range(ROUNDS))
        per = []
        for b in batches:
            assert min(b[k] for k in ("wall_ns", "reps", *FIELDS)) > 0
            calls = size * b["reps"]
            per.append(
                (
                    b["wall_ns"] / calls,
                    b["energy_nj"] / calls / 1_000,
                    b["cpu_ns"] / b["wall_ns"],
                    b["cpu_ns"] / calls,
                    b["instructions"] / calls,
                    b["cycles"] / calls,
                )
            )
        results.append([median(column) for column in zip(*per, strict=True)])
    wall, energy, cores, cpu, ins, cyc = zip(*results, strict=True)
    return {
        "ns": round(median(wall), 4),
        "uJ": round(median(energy), 7),
        "J_per_million_input_tokens": round(median(energy) * size / total, 8),
        "cores": round(median(cores), 3),
        "cpu_ns": round(median(cpu), 3),
        "instructions": round(median(ins), 1),
        "cycles": round(median(cyc), 1),
        "process_ns": [round(t, 4) for t in wall],
        "process_uJ": [round(e, 7) for e in energy],
    }


def validate_counts(group, predictions, labels, lengths, sections):
    assert predictions["regular"] == predictions["serial_regular"] == labels
    assert predictions["sampled"] == predictions["serial_sampled"]
    assert predictions["floor"] == [0] * len(labels)
    for name, counts in predictions.items():
        if name not in ("floor", "tokenx"):
            assert all(
                min(1, n) <= x <= n for x, n in zip(counts, lengths, strict=True)
            )
    # Check every public method against the previous benchmark's counts.
    kind = "parallel" if group in ("mix", "512") else "mixed"
    with (BENCH / f"{kind}-o200k-0.jsonl").open() as stream:
        rows = {Path(r["file"]).stem: r["counts"] for r in map(json.loads, stream)}
    for part, interval in sections.items():
        for name in PUBLIC[1:] + REFERENCE:
            assert predictions[name][interval] == rows[part][name], (name, part)
    for i, n in enumerate(lengths):
        for cap in (512, 1024, 2048):
            if n <= cap:
                assert predictions[f"dense{cap}"][i] == predictions["balanced"][i]
        if n <= 2048:
            assert predictions["wide"][i] == predictions["fast"][i]
        if group == "mix":
            for switch in (256, 512):
                method = "balanced" if n <= switch else "fast"
                assert predictions[f"switch{switch}"][i] == predictions[method][i]
        if n < 32768:
            method = "balanced" if n <= 512 else "wide"
            assert predictions["middle"][i] == predictions[method][i]


def summarize(group):
    hashes, lengths, reference, sections = load_inputs(group)
    size, total = len(reference), sum(reference)
    stats = {
        "files": hashes,
        "calls": size,
        "input_bytes": sum(lengths),
        "input_tokens": total,
        "at_least_20": sum(t >= 20 for t in reference),
        "max_idle_50ms_nj": {},
        "min_batch_ms": {},
        "methods": {},
    }
    predictions = {}
    for key in KEYS:
        methods = operations(key, group)
        processes = []
        for index in range(PROCESSES):
            file = OUT / "measure" / f"{group}-{key}-{index}.json"
            run = json.loads(file.read_text())
            assert (run["key"], run["group"], run["index"]) == (key, group, index)
            assert run["files"] == hashes and run["reference"] == BASE
            assert run["model"] == MODEL and run["millis"] == MILLIS
            assert run["rounds"] == ROUNDS and tuple(run["counts"]) == methods
            assert len(run["measurements"]) == ROUNDS * len(methods)
            if processes:
                assert run["counts"] == processes[0]["counts"]
            processes.append(run)
        stats["max_idle_50ms_nj"][key] = max(p["idle_50ms_nj"] for p in processes)
        stats["min_batch_ms"][key] = round(
            min(row["wall_ns"] for p in processes for row in p["measurements"]) / 1e6, 2
        )
        for name, counts in processes[0]["counts"].items():
            op = f"serial_{name}" if key == "serial" else name
            predictions[op] = counts
            row = timing(processes, name, size, total)
            if name != "floor":
                row.update(errors(reference, counts))
                row["wape_by_input"] = {
                    part: errors(reference[s], counts[s])["wape"]
                    for part, s in sections.items()
                }
            stats["methods"][op] = row
    validate_counts(group, predictions, reference, lengths, sections)
    return stats


def report():
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are enabled")
    previous = json.loads((ROOT / "docs/v2.json").read_bytes())
    assert previous["reference"] == BASE
    for path, sha in previous["sources"].items():
        assert digest(ROOT / path) == sha
    for name, sha in previous["tables"].items():
        assert digest(ROOT / "src/v2" / name) == sha
    data = {
        "model": MODEL,
        "reference": BASE,
        "source": "proc_pid_rusage RUSAGE_INFO_V6 ri_energy_nj",
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "tokenx": "2.2.1",
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "experimental": TRIALS,
        "tables": previous["tables"],
        "groups": {group: summarize(group) for group in GROUPS},
    }
    for op in PUBLIC[1:] + REFERENCE + ("tokenx",):
        row = previous["fresh_o200k_call_mix"][op]
        assert data["groups"]["mix"]["methods"][op]["wape"] == row["wape"]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = json.dumps(report(), indent=2, ensure_ascii=False) + "\n"
    if parser.parse_args().check:
        if data != REPORT.read_text():
            raise ValueError("Energy report changed")
        print("Energy report verified")
    else:
        REPORT.write_text(data)
