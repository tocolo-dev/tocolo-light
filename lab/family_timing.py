"""Audit all repeated measurements against independent counts before aggregation."""

import json

import numpy as np
from boundary_report import validate
from energy import MILLIS, PROCESSES, ROUNDS, digest
from energy_report import timing
from panel_references import model
from profiles import PROFILES
from world_report import summary


def performance(group, i, sha, suite, reference, executable):
    files = {p.name: digest(p) for p in suite.paths(group)}
    runs = []
    for index in range(PROCESSES):
        run = json.loads(suite.runfile(group, i, index).read_bytes())
        validate(run, group, "exact:" + model(i), index, files, sha, suite.timed(group))
        assert run["executable"] == executable
        if runs:
            assert runs[0]["counts"] == run["counts"]
        runs.append(run)
    observed = runs[0]["counts"]
    truth, predictions = reference(group, i, sha, files)
    np.testing.assert_array_equal(truth, observed["regular"])
    methods = {}
    for op, counts in observed.items():
        if op != "regular" and (op != "sampled" or op in predictions):
            np.testing.assert_array_equal(predictions[op], counts)
        stats = timing(runs, op, len(truth), int(truth.sum()))
        stats["wape"] = round(
            float(100 * np.abs(truth - counts).sum() / truth.sum()), 4
        )
        methods[op] = stats
    return {"methods": methods, "files": files, "documents": len(truth)}


def measure(suite, jobs, tables, reference):
    exe = digest(suite.NATIVE / "target/release/v2-benchmark")
    runs = {}
    for group, i in jobs:
        rows = runs.setdefault(group, {})
        rows[PROFILES[i][0]] = performance(group, i, tables[i], suite, reference, exe)
    return {
        "timing_protocol": {
            "processes": PROCESSES,
            "rounds": ROUNDS,
            "target_ms": MILLIS,
            "executable": exe,
        },
        "timings": runs,
        "summaries": {group: summary(list(r.values())) for group, r in runs.items()},
    }
