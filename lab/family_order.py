"""Measure cache sensitivity using the same shuffled requests and fixed routing."""

import argparse
import json
import random

from boundary_labels import OUT
from boundary_report import export, validate
from energy import (
    BASE,
    MILLIS,
    MODEL,
    ROOT,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
)
from energy_report import errors, timing
from profiles import PROFILES
from stride_benchmark import EXACT, paths
from stride_report import reserved
from v2_benchmark import native

DIR = OUT / "order"
REPORT = ROOT / "docs/family-order.json"
ORDERS = ("grouped", "rotating")
OPS = (
    "fixed_o200k",
    "fast",
    "balanced",
    "stride3",
    "direct_auto",
    "corrected_auto",
    "paired",
)
SHARED_OPS = (
    "fixed_o200k",
    "fast",
    "balanced",
    "direct_auto",
    "corrected_auto",
    "averaged",
    "shared",
    "copied",
    "small16",
    "small18",
)
PASSES = 5
COMPACT_OPS = (*OPS[:-1], "pairs", "pooled", "compact", "split")


def shuffled_ids(n):
    shuffled = list(range(n))
    random.Random(58721).shuffle(shuffled)
    return shuffled


def ordered(shared=False):
    labels, *_ = reserved()
    texts = [s for p in paths("reserved", MODEL) for s in json.loads(p.read_bytes())]
    n = len(texts)
    assert n == len(labels) and n % len(EXACT) == 0
    shuffled = shuffled_ids(n)
    grouped = [j for i in range(len(EXACT)) for j in range(i, n, len(EXACT))]
    # A shuffled text always has the same family. Preserve the order of
    # each family's requests when collecting them into consecutive runs.
    truth = [labels[j][EXACT[i % len(EXACT)]] for i, j in enumerate(shuffled)]
    fixed = [labels[j][0] for j in shuffled]
    result = {}
    families = [PROFILES[i][0] for i in EXACT]
    for order, index in (("rotating", list(range(n))), ("grouped", grouped)):
        config = ",".join([order, str(n), *families])
        data = json.dumps(
            [texts[shuffled[i]] for i in index], ensure_ascii=False
        ).encode()
        result[order] = (config, DIR / f"{order}.json", data)
    if shared:
        _, path, data = result["rotating"]
        result["single"] = (f"grouped,{n},o200k", path, data)
    return result, truth, fixed, grouped


def hashes(shared=False, compact=False):
    keys = (
        ("direct8", "corrected8", "shared", "small16", "small18")
        if shared
        else ("stride3", "direct8", "corrected8", "paired")
    )
    weights = {}
    if compact:
        keys = (
            "stride3",
            "direct8",
            "corrected8",
            "pairs",
            "pooled",
            "compact",
            "split",
        )
        weights["compact-context.bin"] = digest(OUT / "compact-context.bin")
    elif shared:
        weights["shared-context.bin"] = digest(OUT / "shared-context.bin")
    for i in EXACT:
        for key in keys:
            p = OUT / f"{key}-{PROFILES[i][0]}.bin"
            weights[p.name] = digest(p)
    return weights


def build(shared=False, compact=False):
    folder = OUT / (
        "compact-native" if compact else "shared-native" if shared else "order-native"
    )
    return native(
        False,
        folder=folder,
        light=private_crate(folder, boundary=True, stride=compact or not shared),
        source="compact_order.rs"
        if compact
        else "shared.rs"
        if shared
        else "family_order.rs",
        reference=False,
    )


def measure(shared=False, compact=False):
    shared = shared or compact
    exe = build(shared, compact)
    orders, *_ = ordered(shared)
    methods = COMPACT_OPS if compact else SHARED_OPS if shared else OPS
    folder = OUT / "compact-order" if compact else OUT / "shared" if shared else DIR
    folder.mkdir(exist_ok=True)
    names = (*ORDERS, "single") if shared else ORDERS
    for _, file, data in orders.values():
        put(file, data)
    read = meter()
    weights = hashes(shared, compact)
    for i in range(PASSES):
        for name in names if i % 2 == 0 else reversed(names):
            config, file, _ = orders[name]
            run = observe(
                name, str(exe), i, read, ROUNDS, MILLIS, [file], methods, config
            )
            run["tables"] = weights
            (folder / f"{name}-{i}.json").write_text(json.dumps(run))
    if weights != hashes(shared, compact):
        raise ValueError("Changed weights")


def report(shared=False, compact=False):
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    shared = shared or compact
    orders, truth, fixed, grouped = ordered(shared)
    methods = COMPACT_OPS if compact else SHARED_OPS if shared else OPS
    folder = OUT / "compact-order" if compact else OUT / "shared" if shared else DIR
    weights = hashes(shared, compact)
    output, counts = {}, {}
    for name, (config, file, raw) in orders.items():
        assert file.read_bytes() == raw
        files = {file.name: digest(file)}
        runs = []
        for i in range(PASSES):
            run = json.loads((folder / f"{name}-{i}.json").read_bytes())
            validate(run, name, config, i, files, weights, methods)
            if runs:
                assert run["counts"] == runs[0]["counts"]
            runs.append(run)
        counts[name] = runs[0]["counts"]
        output[name] = {
            "files": files,
            "max_idle_nj": max(r["idle_50ms_nj"] for r in runs),
            "min_batch_ms": round(
                min(b["wall_ns"] for r in runs for b in r["measurements"]) / 1e6, 2
            ),
            "methods": {
                op: timing(
                    runs,
                    op,
                    len(truth),
                    sum(fixed if op == "fixed_o200k" or name == "single" else truth),
                )
                for op in methods
            },
        }
        if shared:
            if not compact:
                assert counts[name]["shared"] == counts[name]["copied"]
            if name == "single":
                assert counts[name]["fixed_o200k"] == counts[name]["corrected_auto"]
            else:
                old = json.loads((DIR / f"{name}-0.json").read_bytes())["counts"]
                for op in old.keys() & counts[name].keys():
                    assert counts[name][op] == old[op]
            for op, values in counts[name].items():
                target = fixed if op == "fixed_o200k" or name == "single" else truth
                if name == "grouped":
                    target = [target[i] for i in grouped]
                output[name]["methods"][op].update(errors(target, values))
    if compact:
        order = shuffled_ids(len(truth))
        for slot, i in enumerate(EXACT):
            baseline = json.loads((OUT / "panel" / f"dev-{i}.json").read_bytes())[
                "counts"
            ]
            for op in methods[1:]:
                row = baseline[op.removesuffix("_auto")][-len(truth) :]
                assert counts["rotating"][op][slot :: len(EXACT)] == [
                    row[j] for j in order[slot :: len(EXACT)]
                ]
                if i == 0:
                    assert counts["single"][op] == [row[j] for j in order]
    accuracy = {}
    for op in methods:
        v = counts["rotating"][op]
        assert counts["grouped"][op] == [v[i] for i in grouped]
        accuracy[op] = errors(fixed if op == "fixed_o200k" else truth, v)["wape"]
        if shared:
            assert all(
                output[name]["methods"][op]["wape"] == accuracy[op] for name in ORDERS
            )
    earlier = json.loads((ROOT / "docs/stride.json").read_bytes())
    assert (
        accuracy["fixed_o200k"]
        == earlier["groups"]["reserved-gpt-4o"]["methods"]["corrected_auto"]["wape"]
    )
    return {
        "reference": BASE,
        "calls": len(truth),
        "families": [PROFILES[i][0] for i in EXACT],
        "processes": PASSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "table_sha256": weights,
        "wape": accuracy,
        "orders": output,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("measure", "report"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--compact", action="store_true")
    args = cli.parse_args()
    for task in args.tasks:
        if task == "measure":
            measure(compact=args.compact)
        else:
            target = ROOT / "docs/compact-order.json" if args.compact else REPORT
            export(target, report(compact=args.compact), args.check)
