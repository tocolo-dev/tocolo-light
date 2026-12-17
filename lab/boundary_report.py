"""Check the full paired experiment and export aggregate results only."""

import argparse
import json
import math
import platform
import re
import subprocess

from boundary_benchmark import JOBS, OPS, files, shuffle, tables
from boundary_labels import OUT, SUITES
from energy import BASE, MILLIS, MODEL, PROCESSES, ROOT, ROUNDS, digest
from energy_report import errors, load_inputs, timing
from v2_benchmark import FRESH, LAB

REPORT = ROOT / "docs/boundaries.json"


def corpus(group, model):
    paths = files(group, model)
    hashes = {p.name: digest(p) for p in paths}
    if group not in ("mix", "new", "shuffled"):
        assert model == MODEL
        return load_inputs(group)
    if group == "shuffled":
        _, lengths, a, _ = corpus("mix", MODEL)
        _, _, b, _ = corpus("mix", "gpt-4")
        first, second = shuffle(a), shuffle(b)
        if model == "alternate":
            labels = [
                second[i % len(b)] if i % 2 else first[i % len(a)]
                for i in range(2 * len(a))
            ]
        else:
            labels = first if model == MODEL else second
        texts = [s for f in files("mix", MODEL) for s in json.loads(f.read_bytes())]
        assert json.loads(paths[0].read_bytes()) == shuffle(texts)
        return hashes, shuffle(lengths) * len(paths), labels, {}
    lengths, labels, sections = [], [], {}
    for name, path in zip(SUITES if group == "new" else FRESH, paths, strict=True):
        start = len(labels)
        with (LAB / name / "texts.jsonl").open() as raw:
            texts = list(map(json.loads, raw))
        assert json.loads(path.read_bytes()) == texts
        lengths.extend(len(t.encode()) for t in texts)
        with (LAB / name / "labels.tsv").open() as stream:
            labels.extend(int(row.split()[int(model != MODEL)]) for row in stream)
        assert len(labels) == len(lengths)
        sections[name] = slice(start, len(labels))
    return hashes, lengths, labels, sections


def validate(process, group, model, index, hashes, weights, methods=OPS):
    assert process["reference"] == BASE and process["model"] == model
    assert process["group"] == group and process["index"] == index
    assert process["tables"] == weights and process["files"] == hashes
    assert process["millis"] == MILLIS and process["rounds"] == ROUNDS
    assert len(process["measurements"]) == len(methods) * ROUNDS
    assert tuple(process["counts"]) == methods
    assert process["idle_50ms_nj"] >= 0


def check_order(first, group, model, mix):
    # Changing order or switching families must preserve every prediction.
    if group == "mix":
        mix[model] = {op: shuffle(v) for op, v in first.items()}
    if group != "shuffled":
        return
    if model != "alternate":
        assert first == mix[model]
        return
    for name, counts in first.items():
        size = len(mix[MODEL][name])
        assert size % 2 == 1 and len(counts) == 2 * size
        for i, value in enumerate(counts):
            family = "gpt-4" if i % 2 else MODEL
            assert value == mix[family][name][i % size]


def compare(truth, estimates, baseline):
    differences = [
        abs(a - t) - abs(b - t)
        for a, b, t in zip(estimates, baseline, truth, strict=True)
    ]
    return {
        "closer": sum(d < 0 for d in differences),
        "tied": differences.count(0),
        "further": sum(d > 0 for d in differences),
        "absolute_tokens_saved": -sum(differences),
    }


def input_kinds():
    kinds = []
    for name in SUITES:
        for source, kind, _ in json.loads((LAB / name / "groups.json").read_bytes()):
            assert source == name
            kinds.append("rust" if name == "rust3" else kind)
    return kinds


def detail(truth, pred, sections, all_counts, kinds):
    row = errors(truth, pred)
    row["by_source"] = {
        name: errors(truth[part], pred[part])["wape"] for name, part in sections.items()
    }
    if tuple(sections) == SUITES:
        row["versus_fast"] = compare(truth, pred, all_counts["fast"])
        row["versus_balanced"] = compare(truth, pred, all_counts["balanced"])
        diff = [abs(a - b) for a, b in zip(truth, pred, strict=True)]
        amounts = {}
        for kind, miss, count in zip(kinds, diff, truth, strict=True):
            totals = amounts.setdefault(kind, [0, 0])
            totals[0] += miss
            totals[1] += count
        row["wape_by_kind"] = {
            key: round(100 * d / n, 4) for key, (d, n) in amounts.items()
        }
        total, denom = sum(diff), sum(truth)
        row["wape_omitting_source"] = {
            name: round(100 * (total - sum(diff[part])) / (denom - sum(truth[part])), 4)
            for name, part in sections.items()
        }
        indexes = [i for i, n in enumerate(truth) if n >= 20]
        rates = sorted(diff[i] / truth[i] for i in indexes)
        row["p99_pct_20_plus"] = round(100 * rates[math.ceil(len(rates) * 0.99) - 1], 3)
        row["under_by_over_10_pct_20_plus"] = round(
            100 * sum(10 * pred[i] < 9 * truth[i] for i in indexes) / len(indexes), 3
        )
        short = [d for t, d in zip(truth, diff) if t < 20]
        row["mae_under_20"] = round(sum(short) / len(short), 4)
    return row


def summarize(group, model, weights, mix):
    hashes, lengths, truth, sections = corpus(group, model)
    runs = []
    for index in range(PROCESSES):
        path = OUT / "measure" / f"{group}-{model}-{index}.json"
        item = json.loads(path.read_bytes())
        validate(item, group, model, index, hashes, weights)
        if runs:
            assert item["counts"] == runs[0]["counts"]
        runs.append(item)
    predictions = runs[0]["counts"]
    check_order(predictions, group, model, mix)
    assert predictions["regular"] == truth
    assert all(
        min(1, n) <= x <= n
        for counts in predictions.values()
        for x, n in zip(counts, lengths, strict=True)
    )
    rows = {}
    kinds = input_kinds() if group == "new" else []
    for op in OPS:
        row = timing(runs, op, len(truth), sum(truth))
        row.update(detail(truth, predictions[op], sections, predictions, kinds))
        rows[op] = row
    return {
        "model": model,
        "files": hashes,
        "calls": len(lengths),
        "tokens": sum(truth),
        "bytes": sum(lengths),
        "at_least_20": sum(t >= 20 for t in truth),
        "max_idle_50ms_nj": max(r["idle_50ms_nj"] for r in runs),
        "min_batch_ms": round(
            min(b["wall_ns"] for r in runs for b in r["measurements"]) / 1e6, 2
        ),
        "methods": rows,
    }


def report():
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    weights = tables()
    mix = {}
    data = {
        "reference": BASE,
        "platform": platform.platform(),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "table_sha256": weights,
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "groups": {
            f"{group}-{model}": summarize(group, model, weights, mix)
            for group, model in JOBS
        },
    }
    energy = json.loads((ROOT / "docs/energy.json").read_bytes())
    for group, previous in energy["groups"].items():
        latest = data["groups"][f"{group}-{MODEL}"]
        assert previous["files"] == latest["files"]
        for op in ("fast", "balanced", "regular"):
            assert previous["methods"][op]["wape"] == latest["methods"][op]["wape"]
    return data


def export(path, data, check):
    raw = json.dumps(data, indent=2, allow_nan=False)
    raw = (
        re.sub(r"\[[\d.,\s]+\]", lambda m: json.dumps(json.loads(m.group())), raw)
        + "\n"
    )
    if check:
        if path.read_text() != raw:
            raise ValueError(f"Changed report {path.name}")
        print(f"Verified {path.name}")
    else:
        path.write_text(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    export(REPORT, report(), args.check)
