"""Check cross-implementation agreement, error, latency and CPU energy by workload."""

import argparse
import functools
import json

import family_timing
import field_benchmark as suite
import four_report
import language_report
import numpy as np
import practical_report as paired
import query_benchmark as old
import query_report as earlier
import stencil_benchmark as pilot
import stencil_report
from boundary_count import EXACT
from boundary_report import export, validate
from energy import PROCESSES, digest
from energy_report import errors, timing
from field_benchmark import (
    BRIDGES,
    DIR,
    GROUP,
    JOBS,
    OPS,
    SOURCE,
    VALIDATE,
    bridge_file,
    check_frozen,
    paths,
    profiles,
    runfile,
)
from length_bound import summarize
from panel_references import CURRENT
from profiles import PROFILES, ROOT
from transfer_report import distribution

REPORT = ROOT / "docs/field.json"
EARLIER = DIR / "validation.json"
SCORES = DIR / "scores.json"
PAIRS = (
    ("new_fast", "fast"),
    ("new_balanced", "balanced"),
    ("new_balanced", "new_fast"),
    ("new_fast", "bytes4"),
    ("new_balanced", "chars4"),
    ("limit96", "new_fast"),
    ("limit128", "new_fast"),
    ("behind", "new_fast"),
    ("block_plain", "new_balanced"),
)
STUDY = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))


@functools.cache
def layout(group):
    texts = [s for file in paths(group) for s in json.loads(file.read_bytes())]
    b = np.asarray([len(t.encode()) for t in texts])
    return b, np.asarray(list(map(len, texts)))


def load(group, i, sha, files, size):
    return language_report.read_predictions(
        DIR / f"{group}-{i}.bin", OPS, sha, files, size
    )


@functools.cache
def old_tables():
    return old.check_frozen()["tables"]


def reference(group, i, sha, files):
    name = PROFILES[i][0]
    if group == GROUP:
        y = np.fromfile(DIR / f"truth-{i}.bin", "<u4").astype(np.int64)
        previous = {}
    else:
        y, previous = earlier.reference(group, i, old_tables()[name], files)
    data = load(group, i, sha, files, len(y)).astype(np.int64)
    p = dict(zip(OPS, data, strict=True))
    b, c = layout(group)
    assert (data <= b).all()
    np.testing.assert_array_equal(p["bytes4"], (b + 3) // 4)
    np.testing.assert_array_equal(p["chars4"], (c + 3) // 4)
    np.testing.assert_array_equal(p["new_fast"][b <= 2048], p["full_pair"][b <= 2048])
    for limit in (96, 128):
        expected = np.where(
            (b <= limit) | (b >= 8192), p["new_balanced"], p["full_pair"]
        )
        np.testing.assert_array_equal(p[f"limit{limit}"], expected)
    if previous:
        for k in p.keys() & previous.keys():
            np.testing.assert_array_equal(p[k], previous[k])
        if i in pilot.profiles(group):
            tables = json.loads(stencil_report.VALIDATE.read_bytes())["parameters"][
                name
            ]
            baseline = language_report.read_predictions(
                pilot.DIR / f"{group}-{i}.bin", pilot.OPS, tables, files, len(y)
            )
            for k, z in zip(pilot.OPS, baseline, strict=True):
                if k in p:
                    np.testing.assert_array_equal(p[k], z)
    return y, p


def fields(meta):
    # The same original question can supply a title and body, a table,
    # question and query, or several translations. Resample sources independently.
    labels = np.asarray([row[1] for row in meta])
    ids = np.asarray([row[2] for row in meta])
    parts = {k: labels == k for k in sorted(set(labels))}
    strata = []
    sources = np.asarray([s.split("_")[0] for s in labels])
    assert set(sources) == {"programming", "sql", "pairs"}
    for k in sorted(set(sources)):
        use = sources == k
        _, index = np.unique(ids[use], return_inverse=True)
        strata.append((use, index))
        parts[k] = use
    return parts, strata


def differences(y, p, strata):
    boot = paired.bootstrap(y, [p[k] for k in STUDY], strata)
    draws = dict(zip(STUDY, boot, strict=True))
    out = {}
    for a, b in PAIRS:
        gap = abs(p[a] - y) - abs(p[b] - y)
        out[a + "_minus_" + b] = {
            "point_pp": round(float((100 * gap.sum(axis=1) / y.sum(axis=1)).mean()), 5),
            "ci95_pp": paired.interval(draws[a] - draws[b]),
            "closer": int((gap < 0).sum()),
            "ties": int((gap == 0).sum()),
            "further": int((gap > 0).sum()),
        }
    return out


@functools.cache
def inputs():
    raw = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
    target, checks = language_report.independent_counts(raw, SOURCE, DIR)
    np.testing.assert_array_equal(raw, target)
    meta = json.loads((SOURCE / "groups.json").read_bytes())
    assert len(meta) == len(raw)
    return raw, checks, *fields(meta)


def breakdown(group, y, p, parts):
    b, _ = layout(group)
    return {
        k: {
            "texts": int(use.sum()),
            "median_bytes": float(np.median(b[use])),
            "mean_tokens": round(float(y[:, use].mean()), 3),
            "methods": {m: earlier.stats(y[:, use], v[:, use]) for m, v in p.items()},
        }
        for k, use in parts.items()
    }


def panel(group, hashes):
    files = {p.name: digest(p) for p in paths(group)}
    ids = profiles(group)
    rows = [reference(group, i, hashes[i], files) for i in ids]
    y = np.stack([ref for ref, _ in rows])
    p = {k: np.stack([row[k] for _, row in rows]) for k in OPS}
    out = {
        "files": files,
        "texts": int(y.shape[1]),
        "pairs": int(y.size),
        "methods": {k: earlier.stats(y, x) for k, x in p.items()},
        "families": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(v - t).sum()) / float(t.sum()), 5)
                for k, v in row.items()
            }
            for i, (t, row) in zip(ids, rows, strict=True)
        },
    }
    if group == GROUP:
        raw, checks, parts, strata = inputs()
        np.testing.assert_array_equal(y, raw[:, EXACT].T)
        out.update(
            independent=checks,
            groups=breakdown(group, y, p, parts),
            bootstrap={
                "seed": paired.SEED,
                "repeats": paired.REPEATS,
                "source_rows": sum(int(idx.max() + 1) for _, idx in strata),
            },
            differences=differences(y, p, strata),
            tails={k: distribution(y.ravel(), x.ravel()) for k, x in p.items()},
            length=summarize(paths(GROUP), raw),
        )
    elif group == old.GROUP:
        tags = np.asarray(
            [meta[1] for meta in json.loads((old.SOURCE / "groups.json").read_bytes())]
        )
        out["groups"] = breakdown(
            group, y, p, {k: tags == k for k in sorted(set(tags))}
        )
    print(
        group, {k: round(z["wape"], 3) for k, z in out["methods"].items()}, flush=True
    )
    return out


def adapters(manifest):
    counts = json.loads(runfile(GROUP, 0, 0).read_bytes())["counts"]
    raw, _, _, _ = inputs()
    truth = raw[:, 0].tolist()
    assert counts["regular"] == truth
    texts = json.loads(paths(GROUP)[0].read_bytes())
    expected = {
        "bytes4": counts["bytes4"],
        "chars4": counts["chars4"],
        "fast": counts["new_fast"],
        "balanced": counts["new_balanced"],
        "units4": [(len(t.encode("utf-16-le")) + 7) // 8 for t in texts],
    }
    files = {p.name: digest(p) for p in paths(GROUP)}
    out = {}
    for runtime, ops in BRIDGES.items():
        runs = []
        for j in range(PROCESSES):
            row = json.loads(bridge_file(runtime, j).read_bytes())
            validate(row, GROUP, CURRENT, j, files, manifest, ops)
            for op in ops:
                k = "fast" if "fast" in op else "balanced" if "balanced" in op else op
                assert row["counts"][op] == expected[k], op
            runs.append(row)
        assert len({run["version"] for run in runs}) == 1
        out[runtime] = {
            "version": runs[0]["version"],
            "methods": {
                op: {
                    **timing(runs, op, len(truth), sum(truth)),
                    **errors(truth, runs[0]["counts"][op]),
                }
                for op in ops
            },
        }
    return out


def report(stage):
    out = check_frozen()
    hashes = {i: out["parameters"][PROFILES[i][0]] for i in EXACT}
    out["validation"] = {k: panel(k, hashes) for k in VALIDATE}
    if stage != "validation":
        assert out == json.loads(EARLIER.read_bytes())
        out[GROUP] = panel(GROUP, hashes)
    if stage == "report":
        assert out == json.loads(SCORES.read_bytes())
        out.update(family_timing.measure(suite, JOBS, hashes, reference))
        assert out["timing_protocol"]["executable"] == out["executable"]
        target, _, parts, _ = inputs()
        out["libraries"] = four_report.peers(
            target,
            parts,
            hashes,
            folder=DIR,
            group=GROUP,
            suite=OPS,
            reader=load,
            method="new_balanced",
        )
        out["adapters"] = adapters(out["bridge"])
        for runtime, adapter in out["adapters"].items():
            assert adapter["version"] == out["libraries"][runtime]["version"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "scores", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    dest = {"validation": EARLIER, "scores": SCORES, "report": REPORT}
    export(dest[args.stage], report(args.stage), args.check)
