"""Check the cost in accuracy of leaving global run detection out of a draft."""

import argparse
import json
from pathlib import Path

import confirm_report as prior
import number_benchmark
import number_inputs
import numpy as np
import steady_benchmark as suite
import steady_report
import structure
from boundary_report import export
from energy import digest, worker
from guard_report import scores
from language_benchmark import check_inputs
from panel_references import model
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/steady-stress.json"
SHOW = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "selective",
    "full6",
    *suite.NEW,
)


def inputs():
    # Existing validation cases. Recheck both grouping and the independent labels.
    check_inputs(structure.SOURCE, structure.PINNED)
    facts = json.loads(structure.REPORT.read_bytes())
    assert facts["source"] == structure.PINNED
    numbers = json.loads(number_benchmark.REPORT.read_bytes())
    for group, folder in (
        ("numbers", number_inputs.DIR),
        (structure.GROUP, structure.DIR),
    ):
        path = folder / "inputs.json"
        texts = json.loads(path.read_bytes())
        if group == "numbers":
            assert {path.name: digest(path)} == numbers["inputs"]
            assert texts == [t for _, t in number_inputs.samples()]
        else:
            with (structure.SOURCE / "texts.jsonl").open() as source:
                assert texts == list(map(json.loads, source))
        truth = []
        for i in suite.EXACT:
            name = PROFILES[i][0]
            file = folder / f"truth-{i}.bin"
            expected = (
                numbers["families"][name]["independent"]
                if group == "numbers"
                else facts["checks"]["checks"][name]["sha256"]
            )
            assert digest(file) == expected
            truth.append(np.fromfile(file, "<u4").astype(np.int64))
        y = np.stack(truth)
        assert y.shape == (len(suite.EXACT), len(texts)) and y.min() > 0
        parts, _ = prior.categories(group)
        np.testing.assert_array_equal(
            np.stack(list(parts.values())).sum(axis=0), np.ones(len(texts))
        )
        yield group, path, texts, y, parts


def breakdown(y, predictions):
    methods = {}
    for k in SHOW:
        z = predictions[k]
        errors = abs(z - y)
        rates = 100 * errors.sum(axis=1) / y.sum(axis=1)
        family = PROFILES[suite.EXACT[int(rates.argmax())]][0]
        methods[k] = dict(scores(y, z), worst_family=family)
    return {"texts": y.shape[1], "pairs": y.size, "methods": methods}


def report():
    snap = suite.check_frozen()
    data = json.loads(steady_report.REPORT.read_bytes())
    assert all(data[k] == v for k, v in snap.items())
    controls = json.loads(prior.REPORT.read_bytes())
    panels = list(inputs())
    totals = np.concatenate([panel[3] for panel in panels], axis=1)
    rows = {}
    for j, i in enumerate(suite.EXACT):
        with worker(str(suite.EXE), [p[1] for p in panels], "exact:" + model(i)) as (
            _,
            size,
            call,
        ):
            assert size == totals.shape[1] and call("verify", 0)
            np.testing.assert_array_equal(call("regular", 0), totals[j])
            rows[i] = {k: np.asarray(call(k, 0), dtype=np.int64) for k in suite.OPS}
        print(PROFILES[i][0], size, flush=True)
    result = {
        "reference": snap["reference"],
        "driver": digest(Path(__file__)),
        "sources": {
            p.name: digest(p)
            for p in (
                prior.REPORT,
                structure.REPORT,
                number_benchmark.REPORT,
                steady_report.REPORT,
            )
        },
        "groups": {},
    }
    start = 0
    for group, path, texts, y, parts in panels:
        stop = start + len(texts)
        local = {
            i: {k: v[start:stop] for k, v in row.items()} for i, row in rows.items()
        }
        checked = steady_report.verify(texts, local)
        values = {k: np.stack([row[k] for row in local.values()]) for k in SHOW}
        whole = breakdown(y, values)
        for k in ("bytes4", "chars4", "next_fast", "next_balanced"):
            for metric, value in controls["validation"][group]["methods"][k].items():
                assert value == whole["methods"][k][metric], (group, k, metric)
        whole["input"] = digest(path)
        whole["checked_local_scores"] = checked
        whole["categories"] = {
            name: breakdown(y[:, use], {k: v[:, use] for k, v in values.items()})
            for name, use in parts.items()
        }
        result["groups"][group] = whole
        start = stop
    assert start == totals.shape[1]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    export(REPORT, report(), args.check)
