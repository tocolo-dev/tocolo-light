"""Verify the sixth draw, then measure matched sweeps and individual calls."""

import argparse
import json
import os

import energy
import numpy as np
import recount
from accuracy import bootstrap
from build import PIN, digest
from cache_lab import HERE, LAB, OUT, PILOT, REPORT, csv_out, json_out
from evaluate import verify
from first_pass import meter, once
from followup import DEST as EXTRA
from followup import EXE, METHODS, assemble
from isolated import SingleGate
from labels import EXACT, PROFILES, model, oracle
from report import stats, time_summary
from thermal import DEV
from transfer import GROUPS, path

ROOT = LAB / "followup"
ISOLATED = 128
PRESSURE = (0, 8, 32)


def signature():
    return {
        "binary": digest(EXE),
        "reference": PIN,
        "methods": list(METHODS),
        "groups": list(GROUPS),
        "texts": [digest(path(g)) for g in GROUPS],
        "original": digest(HERE / "compact_packs.json"),
        "extra": digest(HERE / "long_packs.json"),
    }


def check(data, lengths):
    np.testing.assert_array_equal(data["regular"], data["y"])
    np.testing.assert_array_equal(data["compact"], data["shared"])
    short = lengths <= 512
    for k in ("pair", "quartet"):
        np.testing.assert_array_equal(data[k][short], data["compact"][short])
    for k in METHODS:
        assert len(data[k]) == len(lengths)
        assert np.all((data[k] >= 0) & (data[k] <= lengths))


def predict(files, i):
    result = {}
    for k in METHODS:
        with energy.worker(str(EXE), files, k + ":" + model(i)) as (_, n, cmd):
            values = np.asarray(cmd(k, 0), dtype=np.int64)
        assert values.shape == (n,)
        result[k] = values
    return result


def inspect():
    verify()
    assemble(True)
    files = [path(g) for g in GROUPS]
    groups = [json.loads(f.read_bytes()) for f in files]
    edges = np.cumsum([0, *map(len, groups)])
    sizes = np.array([len(s.encode()) for texts in groups for s in texts])
    spec = signature()
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == spec
    else:
        json_out(manifest, spec)
    blocks = {}
    for i in EXACT:
        dest = ROOT / f"{i}.npz"
        if dest.exists():
            data = dict(np.load(dest))
            np.testing.assert_array_equal(data["edges"], edges)
        else:
            teacher = oracle(i)
            y = np.asarray([teacher(s) for texts in groups for s in texts], np.int64)
            del teacher
            data = dict(y=y, edges=edges, **predict(files, i))
        check(data, sizes)
        blocks[i] = data
        if not dest.exists():
            np.savez(dest, **data)
        print("verified", i, len(sizes), flush=True)
    recount.verify([s for strings in groups for s in strings], blocks, tables)
    errors()


def tables(i):
    family = PROFILES[i][0]
    return [
        (LAB / f"packs/{family}.tlc").read_bytes(),
        (EXTRA / f"{family}-pair.bin").read_bytes(),
        (EXTRA / f"{family}-quartet.bin").read_bytes(),
    ]


def verify_original():
    # Re-run the old Compact on all earlier validation cases and the frozen
    # fifth draw through the new worker as a guard against a layout mistake.
    from fresh import GROUPS as primary
    from fresh import input_file
    from labels import inputs

    verify()
    assemble(True)
    files = [f for _, g in DEV for f in inputs(g)] + [input_file(g) for g in primary]
    lengths = np.array(
        [len(s.encode()) for p in files for s in json.loads(p.read_bytes())]
    )
    for i in EXACT:
        truth = []
        for folder in ("validation", "scored"):
            with np.load(LAB / f"{folder}/{i}.npz") as data:
                truth.append(data["compact"])
        expected = np.concatenate(truth)
        for k in ("compact", "shared"):
            with energy.worker(str(EXE), files, k + ":" + model(i)) as (_, n, cmd):
                assert n == len(lengths) == len(expected)
                np.testing.assert_array_equal(expected, cmd(k, 0))
        print("earlier parity", i, len(expected), flush=True)


def answers(i, g):
    with np.load(ROOT / f"{i}.npz") as data:
        j = GROUPS.index(g)
        a, b = data["edges"][j : j + 2]
        return {k: data[k][a:b] for k in ("y", *METHODS)}


def errors():
    summary, profiles = [], []
    intervals = {}
    for g in GROUPS:
        blocks = [answers(i, g) for i in EXACT]
        truth = np.stack([b["y"] for b in blocks])
        estimates = {k: np.stack([b[k] for b in blocks]) for k in METHODS}
        n = truth.shape[1]
        ids = json.loads(path(g).with_name(g + "-ids.json").read_bytes())
        assert len(ids) == n
        intervals[g] = bootstrap(
            g, truth, estimates, ids, ("compact", "pair", "quartet")
        )
        for k, z in estimates.items():
            rows = []
            for j, i in enumerate(EXACT):
                rows.append(
                    dict(
                        group=g,
                        method=k,
                        n=n,
                        profile=i,
                        family=PROFILES[i][0],
                        **stats(truth[j], z[j]),
                    )
                )
            profiles.extend(rows)
            passed = sum(20 * r["absolute"] <= r["tokens"] for r in rows)
            summary.append(
                dict(
                    group=g,
                    method=k,
                    n=n,
                    profiles=len(EXACT),
                    under5_cells=passed,
                    worst=max(r["wape"] for r in rows),
                    **stats(truth, z),
                )
            )
    csv_out("followup_profiles.csv", profiles)
    csv_out("followup_accuracy.csv", summary)
    json_out(REPORT / "followup_intervals.json", intervals)


def individual(files, i, order, truth, sequence):
    times = {}
    for k in order:
        with energy.worker(str(EXE), files, k + ":" + model(i)) as (_, n, cmd):
            assert n == ISOLATED
            result = {str(mib): cmd("burst", 256 + mib) for mib in sequence}
            assert all(len(v) == n and min(v) >= 0 for v in result.values())
            np.testing.assert_array_equal(cmd(k, 0), truth[k][:n])
            times[k] = result
    return {"times": times}


def run(single, report):
    verify()
    assemble(True)
    spec = signature()
    assert spec == json.loads((ROOT / "manifest.json").read_bytes())
    gate = read = None
    if not report:
        if not single:
            read = meter()
        gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl"))
    kind = "isolated" if single else "first"
    pairs = [(g, i) for g in GROUPS for i in PILOT]
    trials = {(g, i): [] for g, i in pairs}
    repeats = len(METHODS) * (1 if single else 2)
    for index in range(repeats):
        at = (3 * index) % len(pairs)
        for g, i in pairs[at:] + pairs[:at]:
            shift = (index + PILOT.index(i)) % len(METHODS)
            order = list(METHODS[shift:] + METHODS[:shift])
            position = (index + PILOT.index(i)) % len(PRESSURE)
            sequence = list(PRESSURE[position:] + PRESSURE[:position])
            file = path(g)
            if single:
                texts = json.loads(file.read_bytes())[:ISOLATED]
                file = ROOT / f"inputs/{g}.json"
                if not report:
                    json_out(file, texts)
                assert json.loads(file.read_bytes()) == texts
            dest = ROOT / kind / f"{g}-{i}-{index}.json"
            job = {
                "group": g,
                "profile": i,
                "index": index,
                "order": order,
                "sequence": sequence if single else [64],
                "binary": spec["binary"],
                "input": digest(file),
                "manifest": digest(ROOT / "manifest.json"),
            }
            if not dest.exists():
                assert not report
                truth = answers(i, g)
                if single:
                    result = gate.run(
                        lambda file=file, i=i, order=order, truth=truth, sequence=sequence: (
                            individual([file], i, order, truth, sequence)
                        )
                    )
                else:
                    result = gate.run(
                        lambda file=file, i=i, order=order, truth=truth: once(
                            [file], i, order, truth, read, EXE
                        )
                    )
                json_out(dest, dict(job=job, **result))
                print("accepted", kind, g, i, index, flush=True)
            row = json.loads(dest.read_bytes())
            assert row["job"] == job
            trials[g, i].append(row["times" if single else "results"])
    rows = []
    for (g, i), data in trials.items():
        t = answers(i, g)
        for k in METHODS:
            identity = {
                "group": g,
                "profile": i,
                "model": model(i),
                "method": k,
                "rotations": len(data),
            }
            if single:
                for mib in PRESSURE:
                    values = np.median([r[k][str(mib)] for r in data], axis=0)
                    rows.append(
                        dict(
                            **identity,
                            mib=mib,
                            n=ISOLATED,
                            mean_ns=round(float(values.mean()), 4),
                            median_ns=np.median(values),
                            p95_ns=np.quantile(values, 0.95, method="higher"),
                        )
                    )
            else:
                acc = stats(t["y"], t[k])
                rows.append(
                    dict(
                        **identity,
                        wape=acc["wape"],
                        n=len(t["y"]),
                        **time_summary(data, k),
                    )
                )
    csv_out("followup_" + kind + ".csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("check", "score", "first", "isolated", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    op = ap.parse_args().op
    if op == "check":
        verify_original()
    elif op == "score":
        inspect()
    elif op == "report":
        errors()
        run(False, True)
        run(True, True)
    else:
        run(op == "isolated", False)
