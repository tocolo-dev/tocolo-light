"""Compare process-isolated Rust methods with position and predecessor balance."""

import os
from statistics import median

from adapt_inputs import read
from application import GAP_MS
from build import OUT, digest
from cache_lab import LAB, PILOT, csv_out, json_out
from first_pass import meter, once
from guard_report import guard
from isolated import SingleGate
from packet_time import orders
from quiet import trace


def plan(root, panels, methods):
    matrix = orders(methods)
    cells = [(g, i) for g in panels for i in PILOT]
    stamp = digest(root / "inputs.json")
    for idx in range(len(matrix)):
        s = idx % len(cells)
        for j, (g, i) in enumerate(cells[s:] + cells[:s]):
            job = {
                "profile": i,
                "group": g,
                "index": idx,
                "order": matrix[(idx + cells.index((g, i))) % len(matrix)],
                "manifest": stamp,
            }
            yield root / "runs" / f"{g}-{i}-{idx}.json", job


def execute(job, paths, answers, binaries, clock):
    i = job["profile"]
    g = job["group"]
    truth = answers[i][g]
    assert set(job["order"]) <= truth.keys() and len(truth["y"]) == 32
    data = {}
    for k in job["order"]:
        one = once(
            [paths[g]],
            i,
            [k],
            truth,
            clock,
            binaries[k],
            gap_ms=GAP_MS,
            length_batch=1024,
        )
        assert one["n"] == 32
        data.update(one["results"])
    return {"results": data, "n": 32}


def row(g, i, k, runs):
    quiet = [r for r in runs if r["load"]["during"]["background_peak"] <= 0.10]
    ret = {
        "group": g,
        "profile": i,
        "method": k,
        "rotations": len(runs),
        "quiet": len(quiet),
    }
    for phase in ("first", "pressure", "reuse"):
        for c in ("ns", "energy_nj", "cpu_ns", "cycles", "instructions"):
            ret[phase + "_" + c] = round(
                median(x["results"][k][phase][c] for x in runs), 6
            )
    ret["ipc_nj"] = round(median(x["results"][k]["ipc"]["energy_nj"] for x in runs), 6)
    ret["setup_ns"] = median(x["results"][k]["setup_ns"] for x in runs)
    ret["quiet_ns"] = (
        round(median(x["results"][k]["first"]["ns"] for x in quiet), 6)
        if len(quiet) >= 3
        else ""
    )
    return ret


def run(root, output, paths, binaries, answers, report):
    monitor = OUT / (os.environ["MONITOR"] + ".jsonl")
    trials = {(g, i): [] for g in paths for i in PILOT}
    if not report:
        clock = meter()
        gate = SingleGate(monitor)
    for file, job in plan(root, tuple(paths), tuple(binaries)):
        group, i = job["group"], job["profile"]
        if not file.exists():
            assert not report
            item = gate.run(
                lambda job=job: execute(job, paths, answers, binaries, clock)
            )
            json_out(file, dict(job=job, **item))
            print("accepted", group, i, job["index"], flush=True)
        data = read(file)
        assert data["job"] == job and data["n"] == 32
        assert list(data["results"]) == job["order"]
        for k, r in data["results"].items():
            assert (
                r["first"]["reps"]
                == r["pressure"]["reps"]
                == (1024 if k == "bytes4" else 1)
            )
            assert r["reuse"]["reps"] > 1
        trials[group, i].append(data)
    history = trace(monitor)
    audit = guard(
        history,
        [x[0] for x in history],
        str((root / "runs").relative_to(LAB)),
        len(trials) * len(binaries),
    )
    csv_out("guard.csv", [audit], output)
    records = []
    for (g, i), values in trials.items():
        assert len(values) == len(binaries)
        rows = {k: row(g, i, k, values) for k in binaries}
        for k, r in rows.items():
            for ref in ("before", "after", "chosen", "regular", "sampled", "hf"):
                if ref not in rows:
                    continue
                for c in (
                    "first_ns",
                    "first_energy_nj",
                    "pressure_ns",
                    "reuse_ns",
                    "quiet_ns",
                ):
                    base = rows[ref][c]
                    ratio = r[c] / base if base else None
                    r[ref + "_" + c + "_ratio"] = (
                        round(ratio, 9) if ratio is not None else ""
                    )
            records.append(r)
    csv_out("times.csv", records, output)
    return records
