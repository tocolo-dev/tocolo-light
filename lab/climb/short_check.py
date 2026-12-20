"""Before the third test, verify the Rust estimator on previously seen data."""

import json

import energy
import numpy as np
from accuracy import metrics, write_csv
from build import HERE, OUT, digest
from labels import EXACT, PROFILES, inputs, model
from pack import ROOT
from short import EXE

METHODS = (
    "segmented",
    "stride",
    "long512",
    "long2048",
    "long4096",
    "dict16",
    "dict17",
    "dict18",
    "bare",
    "bare16",
    "bare18",
    "fullv3",
    "halfv3",
)
CUTOFF = {"long512": 512, "long2048": 2048, "long4096": 4096}


def check_assets(ids):
    packs = json.loads((HERE / "segment_packs.json").read_bytes())
    info = json.loads((HERE / "segment_parameters.json").read_bytes())
    for i in ids:
        family = PROFILES[i][0]
        assert digest(ROOT / f"{family}.tlw") == packs[family]
        assert (
            digest(OUT / "word_counts" / f"{family}.bin")
            == info["profiles"][family]["sha256"]
        )
    for bits, sha in info["shared"].items():
        assert digest(OUT / "word_counts" / f"shared-{bits}.bin") == sha


def compare(tag, ids):
    folder = OUT / tag
    meta = json.loads((folder / "manifest.json").read_bytes())
    groups = meta["groups"]
    paths = [p for g in groups for p in inputs(g)]
    assert [digest(p) for p in paths] == meta["data"]
    nbytes = np.array(
        [len(t.encode()) for p in paths for t in json.loads(p.read_bytes())]
    )
    results = {}
    for i in ids:
        with np.load(folder / f"{i}.npz") as src:
            edges = src["slices"]
            d = {k: src[k] for k in ("y", "five", "sel")}
        with energy.worker(str(EXE), paths, model(i)) as (_, n, call):
            assert n == len(nbytes) == len(d["y"])
            for k in ("five", "sel", "scan", "words", *METHODS):
                z = np.array(call(k, 0), dtype=np.int64)
                if k in ("five", "sel"):
                    np.testing.assert_array_equal(d[k], z)
                d[k] = z
                if k not in ("sel", "five"):
                    assert np.all((z >= (nbytes > 0)) & (z <= nbytes))
                    long = nbytes > CUTOFF.get(k, 128)
                    above = (
                        d["sel"]
                        if k.startswith("bare") or k.endswith("v3")
                        else d["five"]
                    )
                    np.testing.assert_array_equal(z[long], above[long])
        # Compare the three separate loops before recording metrics.
        np.testing.assert_array_equal(d["segmented"], d["scan"])
        np.testing.assert_array_equal(d["segmented"], d["words"])
        if PROFILES[i][0] == "mistral-legacy":
            np.testing.assert_array_equal(d["segmented"], d["five"])
        results[i] = d
        print(tag, PROFILES[i][0], n, flush=True)
    for j, g in enumerate(groups):
        a, b = edges[j : j + 2]
        y = np.stack([d["y"][a:b] for d in results.values()])
        for k in ("five", "sel", *METHODS):
            z = np.stack([d[k][a:b] for d in results.values()])
            err = np.abs(z - y)
            yield {
                "stage": tag,
                "group": g,
                "method": k,
                "strings": b - a,
                "profiles": len(ids),
                "evaluations": y.size,
                "profiles_at_most5": int((20 * err.sum(axis=1) <= y.sum(axis=1)).sum()),
                **metrics(y, z),
            }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use checks")
    check_assets(EXACT)
    rows = []
    for stage in ("validation", "heldout", "repeat", "by_size"):
        rows.extend(compare(stage, (0,) if stage == "by_size" else EXACT))
    print("Checked", sum(d["evaluations"] for d in rows if d["method"] == "segmented"))
    write_csv("short_development.csv", rows)
