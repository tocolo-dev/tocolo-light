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
from stride_benchmark import EXACT, paths, tables
from stride_report import reserved
from v2_benchmark import native

DIR = OUT / "order"
NATIVE = OUT / "order-native"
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
PASSES = 5


def ordered():
    labels, *_ = reserved()
    texts = [s for p in paths("reserved", MODEL) for s in json.loads(p.read_bytes())]
    n = len(texts)
    assert n == len(labels) and n % len(EXACT) == 0
    shuffled = list(range(n))
    random.Random(58721).shuffle(shuffled)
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
    return result, truth, fixed, grouped


def hashes():
    weights = {}
    for i in EXACT:
        family = PROFILES[i][0]
        weights.update(tables(family))
        p = OUT / f"paired-{family}.bin"
        weights[p.name] = digest(p)
    return weights


def build():
    return native(
        False,
        folder=NATIVE,
        light=private_crate(NATIVE, boundary=True, stride=True),
        source="family_order.rs",
        reference=False,
    )


def measure():
    exe = build()
    orders, *_ = ordered()
    for _, file, data in orders.values():
        put(file, data)
    read = meter()
    weights = hashes()
    for i in range(PASSES):
        for name in ORDERS if i % 2 == 0 else reversed(ORDERS):
            config, file, _ = orders[name]
            run = observe(name, str(exe), i, read, ROUNDS, MILLIS, [file], OPS, config)
            run["tables"] = weights
            (DIR / f"{name}-{i}.json").write_text(json.dumps(run))
    if weights != hashes():
        raise ValueError("Changed weights")


def report():
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    orders, truth, fixed, grouped = ordered()
    weights = hashes()
    output, counts = {}, {}
    for name, (config, file, raw) in orders.items():
        assert file.read_bytes() == raw
        files = {file.name: digest(file)}
        runs = []
        for i in range(PASSES):
            run = json.loads((DIR / f"{name}-{i}.json").read_bytes())
            validate(run, name, config, i, files, weights, OPS)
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
                    runs, op, len(truth), sum(fixed if op == "fixed_o200k" else truth)
                )
                for op in OPS
            },
        }
    accuracy = {}
    for op in OPS:
        v = counts["rotating"][op]
        assert counts["grouped"][op] == [v[i] for i in grouped]
        accuracy[op] = errors(fixed if op == "fixed_o200k" else truth, v)["wape"]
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
    args = cli.parse_args()
    for task in args.tasks:
        if task == "measure":
            measure()
        else:
            export(REPORT, report(), args.check)
