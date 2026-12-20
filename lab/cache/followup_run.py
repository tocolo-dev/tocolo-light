"""Verify the sixth draw, then measure matched sweeps and individual calls."""

import argparse
import json

import energy
import numpy as np
import recount
from build import PIN, digest
from cache_lab import HERE, LAB, json_out
from evaluate import verify
from followup import DEST as EXTRA
from followup import EXE, METHODS, assemble
from labels import EXACT, PROFILES, model, oracle
from study import Study
from thermal import DEV
from transfer import GROUPS, path

ROOT = LAB / "followup"
STUDY = Study(ROOT, EXE, GROUPS, METHODS, path, ("compact", "pair", "quartet"))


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
            data = dict(y=y, edges=edges, **STUDY.predict(files, i))
        check(data, sizes)
        blocks[i] = data
        if not dest.exists():
            np.savez(dest, **data)
        print("verified", i, len(sizes), flush=True)
    recount.verify([s for strings in groups for s in strings], blocks, tables)
    STUDY.errors()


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


def run(single, report):
    verify()
    assemble(True)
    STUDY.run(single, report, signature())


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
        STUDY.errors()
        run(False, True)
        run(True, True)
    else:
        run(op == "isolated", False)
