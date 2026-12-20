"""Check development parity first. Only score the fresh draw after freezing the counter."""

import argparse
import json

import energy
import numpy as np
from accuracy import metrics
from build import PIN, digest, verify_export
from cache_lab import HERE, LAB, OUT, csv_out, json_out
from compare import EXE, METHODS
from fresh import FRESH, GROUPS, input_file
from labels import EXACT, PROFILES, group_counts, inputs, model, oracle
from thermal import DEV, FOLDER
from weights import assemble

ALL = (*METHODS, "fallback", "reported")


def verify():
    verify_export()
    assemble(True)
    original = json.loads((HERE.parent / "climb/segment_packs.json").read_bytes())
    for i in EXACT:
        family = PROFILES[i][0]
        assert digest(OUT / f"packs/{family}.tlw") == original[family]


def count(i, paths):
    with energy.worker(str(EXE), paths, "all:" + model(i)) as (_, n, call):
        values = {k: np.asarray(call(k, 0), np.int64) for k in ALL}
    assert all(len(row) == n for row in values.values())
    np.testing.assert_array_equal(values.pop("reported"), values["compact"])
    fallback = values["fallback"].astype(bool)
    np.testing.assert_array_equal(
        values["regular"][fallback], values["sampled"][fallback]
    )
    return values


def current(tag, groups):
    folder = LAB / tag
    paths = [p for _, _, pp in groups for p in pp]
    signature = {
        "binary": digest(EXE),
        "reference": PIN,
        "packs": digest(HERE / "compact_packs.json"),
        "names": [g for _, g, _ in groups],
        "files": [digest(p) for p in paths],
        "methods": list(ALL),
    }
    check = folder / "manifest.json"
    if check.is_file():
        assert json.loads(check.read_bytes()) == signature
    else:
        json_out(check, signature)
    return folder, paths


def assess(dev):
    verify()
    tag = "validation" if dev else "scored"
    if dev:
        groups = [(s, g, inputs(g)) for s, g in DEV]
    else:
        assert (HERE / "fresh.json").read_bytes() == (
            FRESH / "manifest.json"
        ).read_bytes()
        groups = [(None, g, [input_file(g)]) for g in GROUPS]
    folder, paths = current(tag, groups)
    rows = []
    for i in EXACT:
        file = folder / f"{i}.npz"
        if file.is_file():
            data = dict(np.load(file))
        else:
            if dev:
                truth = [group_counts(s, i, g) for s, g, _ in groups]
            else:
                # Independent tokenizer implementation first. A discrepancy is
                # an evaluation error, never a training signal.
                teacher = oracle(i)
                truth = [
                    {
                        "y": np.array(
                            [teacher(t) for t in json.loads(pp[0].read_bytes())],
                            dtype=np.int64,
                        )
                    }
                    for _, _, pp in groups
                ]
                del teacher
            data = count(i, paths)
            data["slices"] = np.cumsum([0, *[len(d["y"]) for d in truth]])
            data["y"] = np.concatenate([d["y"] for d in truth])
            np.testing.assert_array_equal(
                data["regular"], data["y"], err_msg=PROFILES[i][0]
            )
            if dev:
                arch = np.load(FOLDER / f"counts/{i}.npz")
                np.testing.assert_array_equal(arch["old"], data["segmented"])
                np.testing.assert_array_equal(arch["slices"], data["slices"])
                for j, t in enumerate(truth):
                    a, b = data["slices"][j : j + 2]
                    for k in t.keys() & data.keys():
                        np.testing.assert_array_equal(
                            t[k], data[k][a:b], err_msg=f"{i} {k} {j}"
                        )
                for k in ("repeat_documents", "repeat_rust", "contexts"):
                    j = [g for _, g, _ in groups].index(k)
                    a, b = data["slices"][j : j + 2]
                    # Only short-string lookups differ between layouts.
                    sizes = np.array(
                        [
                            len(t.encode())
                            for p in inputs(k)
                            for t in json.loads(p.read_bytes())
                        ]
                    )
                    check = sizes > 128
                    np.testing.assert_array_equal(
                        data["compact"][a:b][check], arch["main"][a:b][check]
                    )
            np.savez(file, **data)
        for j, (_, g, _) in enumerate(groups):
            a, b = data["slices"][j : j + 2]
            y = data["y"][a:b]
            for k in METHODS:
                z = data[k][a:b]
                info = metrics(y, z)
                rows.append(
                    dict(
                        group=g,
                        profile=i,
                        method=k,
                        n=int(b - a),
                        tokens=int(y.sum()),
                        absolute=int(np.abs(z - y).sum()),
                        fallback=int(data["fallback"][a:b].sum())
                        if k == "sampled"
                        else "",
                        **info,
                    )
                )
        print("checked", tag, i, len(data["y"]), flush=True)
    csv_out("accuracy.csv", rows, folder)


def reference(dev, g, i):
    folder = LAB / ("validation" if dev else "scored")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    assert manifest["binary"] == digest(EXE)
    j = manifest["names"].index(g)
    with np.load(folder / f"{i}.npz") as data:
        a, b = data["slices"][j : j + 2]
        return {k: data[k][a:b] for k in (*METHODS, "y", "fallback")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("development", "fresh"))
    if not __debug__:
        raise RuntimeError("Use checks")
    assess(ap.parse_args().phase == "development")
