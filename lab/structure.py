"""Count generated strings with frozen estimators and two independent references."""

import argparse
import json

import field_benchmark as field
import lean_benchmark as lean
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest
from language_benchmark import capture, check_inputs, verify
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import LAB
from world_benchmark import light

GROUP = "structured15"
SOURCE = LAB / GROUP
DIR = OUT / GROUP
REPORT = ROOT / "docs/structure.json"
PINNED = {
    "groups.json": "255eb2dabec9218f8279afd0e069202f51b78fe159621d4973cf02e55e4b7dd4",
    "labels.tsv": "e77a8b97511f408237a0cffca86c9ab9a94bda634565d5520d570b23f1204829",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
    "texts.jsonl": "18ebebbb57b9a7442dd7ca8843c1a4df77a5d5540a4317cc79072fb5fb3300c9",
}


def workers():
    for folder, config, ids in (
        ("field", field, EXACT),
        ("lean", lean, lean.pilot.PILOT),
    ):
        snap = json.loads(
            (
                config.DIR / ("frozen.json" if config is field else "validation.json")
            ).read_bytes()
        )
        exe = config.NATIVE / "target/release/v2-benchmark"
        assert digest(exe) == snap["executable"]
        tables = snap["parameters" if config is field else "tables"]
        for i in ids:
            assert tables[PROFILES[i][0]] == config.weights(i)
        yield folder, config, ids, exe, tables


def report():
    import numpy as np
    from language_report import independent_counts, read_predictions
    from query_report import stats
    from structure_inputs import cases

    check_inputs(SOURCE, PINNED)
    data = DIR / "inputs.json"
    texts = json.loads(data.read_bytes())
    groups = json.loads((SOURCE / "groups.json").read_bytes())
    assert list(cases()) == [
        (k, n, s) for (_, k, n), s in zip(groups, texts, strict=True)
    ]
    sizes = np.asarray([n for _, _, n in groups])
    kinds = np.asarray([k for _, k, _ in groups])
    lengths = np.asarray([len(s.encode()) for s in texts])
    assert (lengths >= sizes).all()
    raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    y, checks = independent_counts(raw, SOURCE, DIR)
    result = {
        "reference": BASE,
        "source": PINNED,
        "checks": checks,
        "texts": len(texts),
        "bytes": int(lengths.sum()),
    }
    prev = {}
    for name, config, ids, exe, tables in workers():
        target = y[:, ids].T
        rows = []
        for i in ids:
            item = read_predictions(
                DIR / name / f"{GROUP}-{i}.bin",
                config.OPS,
                tables[PROFILES[i][0]],
                {"inputs.json": digest(data)},
                len(texts),
            ).astype(np.int64)
            assert (item <= lengths).all()
            by_key = dict(zip(config.OPS, item, strict=True))
            if i in prev:
                for op in prev[i].keys() & by_key.keys():
                    np.testing.assert_array_equal(prev[i][op], by_key[op])
            else:
                prev[i] = by_key
            rows.append(by_key)
        methods = (
            (
                "bytes4",
                "chars4",
                "fast",
                "balanced",
                "new_fast",
                "new_balanced",
                "limit128",
                "block_plain",
            )
            if config is field
            else (
                "new_fast",
                "new_balanced",
                "tech_direct",
                "tech_stride",
                "joint_three",
                "joint_five",
                "word",
            )
        )
        pred = {k: np.stack([row[k] for row in rows]) for k in methods}

        def group(mask, target=target, pred=pred):
            t = target[:, mask]
            out = {k: stats(t, p[:, mask]) for k, p in pred.items()}
            return {
                "texts": int(mask.sum()),
                "min_bytes": int(lengths[mask].min()),
                "max_bytes": int(lengths[mask].max()),
                "wape": {k: v["wape"] for k, v in out.items()},
                "bias": {k: v["bias"] for k, v in out.items()},
                "worst_family": {k: v["max_wape"] for k, v in out.items()},
            }

        full = {}
        for label in sorted(set(kinds.tolist())):
            mask = kinds == label
            full[label] = {
                "all": group(mask),
                **{str(n): group(mask & (sizes == n)) for n in np.unique(sizes)},
            }
            print(
                name,
                label,
                *[round(v, 2) for v in full[label]["all"]["wape"].values()],
                flush=True,
            )
        result[name] = {
            "build": digest(exe),
            "families": [PROFILES[i][0] for i in ids],
            "summary": group(lengths > 0),
            "kinds": full,
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("reference", "score", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "reference":
            verify(SOURCE, PINNED, DIR)
        elif task == "score":
            check_inputs(SOURCE, PINNED)
            for name, config, ids, exe, tables in workers():
                capture(
                    exe,
                    GROUP,
                    [DIR / "inputs.json"],
                    config.OPS,
                    config.weights,
                    DIR / name,
                    ids,
                    light,
                )
        else:
            export(REPORT, report(), args.check)
