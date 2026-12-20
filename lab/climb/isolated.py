"""Secondary latency diagnostic. No changes to policies or primary timings."""

import argparse
import json
import os
import statistics
import subprocess
import time
from bisect import bisect_right
from collections import defaultdict
from functools import partial

import numpy as np
from accuracy import write_csv
from build import HERE, OUT, PIN, digest, put, verify_export
from labels import PILOT, PROFILES, inputs, model
from measure import PROCESSES
from quiet import Gate
from sensitivity import SECONDS, preceding
from short import CRATE
from short_test import reference
from timings import check, trace

EXE = CRATE / "target/release/replay"
FOLDER = OUT / "isolated"
GROUP = "short_mixed"
METHODS = ("regular", "segmented", "bytes4")
SIZES = (0, 8)


def build():
    verify_export()
    put(CRATE / "src/bin/replay.rs", (HERE / "isolated.rs").read_bytes())
    flags = ["--locked", "--offline", "-j1", "--release", "--bin", "replay"]
    subprocess.run(
        ["cargo", "clippy", *flags, "--", "-D", "warnings"], cwd=CRATE, check=True
    )
    subprocess.run(["cargo", "build", *flags], cwd=CRATE, check=True)


class SingleGate(Gate):
    """Use the original criteria plus 30 seconds without a compiler or test."""

    def ready(self):
        while True:
            pre = super().ready()
            rows = trace(self.path, live_only=True)
            times = [r[0] for r in rows]
            start = bisect_right(times, pre["end"] - SECONDS) - 1
            if start >= 0 and all(not (r[3] or r[4]) for r in rows[start:]):
                return pre
            time.sleep(1)


def run(job, pack, path, truth):
    cmd = [EXE, job["model"], pack, path, str(job["index"]), str(job["mib"])]
    data = np.asarray(json.loads(subprocess.check_output(cmd)), dtype=np.int64)
    assert data.shape == (len(truth["y"]), len(METHODS), 2)
    assert (data[:, :, 1] >= 0).all()
    for j, method in enumerate(METHODS):
        np.testing.assert_array_equal(data[:, j, 0], truth[method])
    return {"job": job, "ns": data[:, :, 1].tolist()}


def measure():
    folder = FOLDER
    folder.mkdir(exist_ok=True)
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    binary = digest(EXE)
    (path,) = inputs(GROUP)
    for index in range(PROCESSES):
        for i in PILOT[index:] + PILOT[:index]:
            pack = OUT / "packs" / (PROFILES[i][0] + ".tlw")
            truth = reference(GROUP, i)
            for mib in SIZES[:: (-1 if (index + i) % 2 else 1)]:
                job = {
                    "model": model(i),
                    "index": index,
                    "mib": mib,
                    "input": digest(path),
                    "pack": digest(pack),
                    "binary": binary,
                    "reference": PIN,
                }
                file = folder / f"{i}-{mib}-{index}.json"
                if file.exists():
                    assert json.loads(file.read_bytes())["job"] == job
                    continue
                result = gate.run(partial(run, job, pack, path, truth))
                put(file, json.dumps(result).encode())
                print("accepted", i, mib, index, flush=True)
    report()


def metrics(ns):
    out = {}
    for j, k in enumerate(METHODS):
        col = ns[:, j]
        out[k + "_mean_ns"] = float(col.mean())
        out[k + "_p50_ns"] = float(np.median(col))
        out[k + "_p95_ns"] = float(np.quantile(col, 0.95, method="higher"))
    saved = ns[:, 0] - ns[:, 1]
    out["paired_median_savings_ns"] = float(np.median(saved))
    out["segmented_faster_pct"] = float((saved > 0).mean() * 100)
    return out


def report():
    history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
    times = [r[0] for r in history]
    binary = digest(EXE)
    (path,) = inputs(GROUP)
    lengths = np.array([len(s.encode()) for s in json.loads(path.read_bytes())])
    panels = {
        "all": lengths > 0,
        "1-128": lengths <= 128,
        "129-1024": (lengths > 128) & (lengths <= 1024),
        "1025+": lengths > 1024,
    }
    per = defaultdict(list)
    guards = []
    for file in sorted(FOLDER.glob("*.json")):
        row = json.loads(file.read_bytes())
        j = row["job"]
        name = j["model"]
        mib = j["mib"]
        i = next(k for k in PILOT if model(k) == name)
        assert j["reference"] == PIN and j["binary"] == binary
        assert j["input"] == digest(path) and mib in SIZES
        assert j["pack"] == digest(OUT / "packs" / (PROFILES[i][0] + ".tlw"))
        pre = preceding(history, times, row["load"]["during"]["start"])
        assert pre["build_free"]
        audit = check(row, times, history)
        audit.update(
            clear_30s=pre["build_free"], pre_30s_peak_background=pre["max_background"]
        )
        guards.append(
            dict(model=name, index=j["index"], mib=mib, **audit, binary=binary)
        )
        ns = np.asarray(row["ns"])
        assert ns.shape == (len(lengths), len(METHODS)) and (ns >= 0).all()
        for key, panel in panels.items():
            per[name, mib, key].append((j["index"], metrics(ns[panel])))
    assert len(per) == len(PILOT) * len(SIZES) * len(panels)
    output = []
    for (name, mib, panel), records in sorted(per.items()):
        assert sorted(i for i, _ in records) == list(range(PROCESSES))
        a = {
            k: round(statistics.median(r[k] for _, r in records), 4)
            for k in records[0][1]
        }
        output.append(
            dict(
                model=name,
                intervening_mib=mib,
                bytes=panel,
                n=int(panels[panel].sum()),
                **a,
                ratio_of_means=round(a["regular_mean_ns"] / a["segmented_mean_ns"], 4),
            )
        )
    write_csv("isolated.csv", output)
    write_csv("isolated_monitor.csv", guards)
    print("Verified", len(guards), "processes,", len(output), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["build", "time", "report"])
    if not __debug__:
        raise RuntimeError("Use checks")
    {"build": build, "time": measure, "report": report}[parser.parse_args().op]()
