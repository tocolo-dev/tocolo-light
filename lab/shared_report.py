"""Check shared and independent corrections across routed and single-family counts."""

import argparse
import json
from collections import Counter

from boundary_labels import OUT, RESERVED, SUITES
from boundary_report import export
from energy import MODEL, ROOT, digest, worker
from energy_report import errors, load_inputs
from family_order import SHARED_OPS, build, measure, report, shuffled_ids
from profiles import PROFILES
from stride_benchmark import EXACT, paths
from v2_benchmark import FRESH, LAB

REPORT = ROOT / "docs/shared.json"
COMPARE = tuple(k for k in SHARED_OPS if k not in ("fixed_o200k", "copied"))


def replay(exe, group, names, earlier, columns, single):
    files = paths(group, MODEL)
    chunks = {}
    labels = []
    sizes = []
    for name, file in zip(names, files, strict=True):
        d = LAB / name
        with (d / "texts.jsonl").open() as raw:
            texts = list(map(json.loads, raw))
        assert texts == json.loads(file.read_bytes())
        start = len(labels)
        with (d / "labels.tsv").open() as rows:
            for s, row in zip(texts, rows, strict=True):
                sizes.append(len(s.encode()))
                labels.append(list(map(int, row.split())))
        chunks[name] = slice(start, len(labels))

    profiles = {}
    pooled = {k: Counter() for k in names}
    targets = Counter()
    if group == "reserved":
        order = shuffled_ids(len(labels))
        recorded = {
            k: json.loads((OUT / "shared" / f"{k}-0.json").read_bytes())["counts"]
            for k in ("rotating", "single")
        }
    for slot, i in enumerate(EXACT):
        family = PROFILES[i][0]
        truth = [row[i] for row in labels]
        old = earlier["profiles"][family]
        assert sum(truth) == old["tokens"]
        config = f"grouped,{len(labels)},{family}"
        with worker(str(exe), files, config) as (_, size, command):
            assert size == len(labels)
            counts = {key: command(key, 0) for key in COMPARE}
            assert command("copied", 0) == counts["shared"]
        for name, chunk in chunks.items():
            targets[name] += sum(truth[chunk])
        stats = {}
        for key, values in counts.items():
            assert all(min(n, 1) <= v <= n for n, v in zip(sizes, values, strict=True))
            err = [abs(v - t) for v, t in zip(values, truth, strict=True)]
            rate = round(100 * sum(err) / sum(truth), 4)
            if key in columns:
                assert rate == old["wape"][columns.index(key)]
            if group == "reserved":
                # Verify the timed routes against independent runs with only
                # one family present, including every switched request.
                got = recorded["rotating"][key][slot :: len(EXACT)]
                assert got == [values[j] for j in order[slot :: len(EXACT)]]
                if i == 0:
                    assert recorded["single"][key] == [values[j] for j in order]
                    assert rate == single[key]["wape"]
            stats[key] = rate
            for name, chunk in chunks.items():
                pooled[name][key] += sum(err[chunk])
        profiles[family] = stats
    overall = sum(pooled.values(), Counter())
    return {
        "files": {p.name: digest(p) for p in files},
        "labels_sha256": {k: digest(LAB / k / "labels.tsv") for k in names},
        "texts": len(labels),
        "tokens": sum(targets.values()),
        "profiles": profiles,
        "pooled_wape": {
            k: round(100 * overall[k] / sum(targets.values()), 4) for k in COMPARE
        },
        "by_source": {
            name: {k: round(100 * errs[k] / targets[name], 4) for k in COMPARE}
            for name, errs in pooled.items()
        },
    }


def lengths(exe, group, earlier):
    hashes, sizes, truth, _ = load_inputs(group)
    files = paths(group, MODEL)
    assert hashes == earlier["files"]
    config = f"grouped,{len(sizes)},o200k"
    with worker(str(exe), files, config) as (_, n, command):
        assert n == len(sizes)
        counts = {key: command(key, 0) for key in COMPARE}
        assert counts["shared"] == command("copied", 0)
    scores = {}
    for key, values in counts.items():
        assert all(1 <= v <= n for n, v in zip(sizes, values, strict=True))
        scores[key] = errors(truth, values)["wape"]
        if key in earlier["methods"]:
            assert scores[key] == earlier["methods"][key]["wape"]
    return {"calls": len(sizes), "files": hashes, "wape": scores}


def summarize():
    result = report(shared=True)
    exe = build(shared=True)
    old = json.loads((ROOT / "docs/boundary-profiles.json").read_bytes())
    stride = json.loads((ROOT / "docs/stride.json").read_bytes())
    recent = stride["reserved_exact"]
    result["o200k_lengths"] = {
        k: lengths(exe, k, stride["groups"][k + "-gpt-4o"]) for k in ("512", "128000")
    }
    result["validation"] = {
        group: replay(
            exe, group, names, base, columns, result["orders"]["single"]["methods"]
        )
        for group, names, base, columns in (
            ("reserved", RESERVED, recent, recent["columns"]),
            ("new", SUITES, old["new"], old["columns"]),
            ("mix", FRESH, old["mix"], old["columns"]),
        )
    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("measure", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for task in args.tasks:
        if task == "measure":
            measure(shared=True)
        else:
            export(REPORT, summarize(), args.check)
