"""Post-hoc alternatives using fixed weights. Check all changed implementations.

The comparison includes two implementations of each tagged lookup in one
executable. Exact-on-short controls and sample configurations are diagnostics
on the same data, never a fresh accuracy claim.
"""

import argparse
import json
import os
import subprocess

import energy
import numpy as np
from accuracy import metrics, write_csv
from build import FIELD, HERE, OUT, PROJECT, control, digest, put, verify_export
from labels import EXACT, PROFILES, group_counts, inputs, model
from measure import timed
from quiet import Gate

CRATE = OUT / "variants"
EXE = FIELD / "target/release/sweep"
CACHE = OUT / "other"
GROUPS = (
    "reserve_cmd",
    "everyday",
    "longform",
    "test_commands",
    "test_mixed",
    "test_documents",
    "test_rust",
)
SAMPLES = {"sample256": "flag256", "sample1024": "flag1024", "adaptive": "flagadaptive"}
PACKED = {"packed_six": "six", "packed_hot": "specialized", "packed_hybrid": "hybrid"}
ROUTES = {
    "short_v3": ("sel", 128),
    "short_five": ("five", 128),
    "short_hot": ("specialized", 128),
    "first_kib": ("five", 1024),
}
METHODS = [
    "regular",
    "five",
    "sel",
    "six",
    "specialized",
    "hybrid",
    *PACKED,
    *ROUTES,
    *SAMPLES,
]


def build():
    verify_export()
    # Duplicate only the tagged lookups. Everything else, including the
    # scoring weights, is identical to the frozen worker.
    source = OUT / "bench-core"
    core = OUT / "other-core"
    for p in source.rglob("*"):
        if p.is_file():
            raw = p.read_bytes()
            if p == source / "src/v3/mod.rs":
                raw += b"\n#[allow(missing_docs)] pub mod packed;\n#[allow(missing_docs)] pub mod packed_hot;\n"
            put(core / p.relative_to(source), raw)
    put(core / "src/v3/packed.rs", (HERE / "indexed.rs").read_bytes())
    put(
        core / "src/v3/packed_hot.rs",
        control("src/v3/specialized.rs", "b505521f0ebdf005bea3532e434b4dd7637bce89"),
    )
    manifest = (
        (FIELD / "Cargo.toml").read_text().replace('name="shootout"', 'name="sweep"')
    )
    manifest = "".join(
        line
        for line in manifest.splitlines(keepends=True)
        if not line.startswith("legacy=")
    )
    manifest = manifest.replace("../bench-core", "../other-core")
    lock = (
        (HERE / "Cargo.lock").read_text().replace('name = "shootout"', 'name = "sweep"')
    )
    lock = lock.replace(
        '[[package]]\nname = "policy-light"\nversion = "0.1.0"\n\n', ""
    ).replace(' "policy-light",\n', "")
    put(CRATE / "Cargo.toml", manifest.encode())
    put(CRATE / "Cargo.lock", lock.encode())
    put(CRATE / "src/main.rs", (HERE / "alternatives.rs").read_bytes())
    put(CRATE / "src/metered.rs", (PROJECT / "lab/metered.rs").read_bytes())
    subprocess.run(
        [
            "cargo",
            "build",
            "--bin",
            "sweep",
            "--locked",
            "--offline",
            "--release",
            "-j1",
            "--target-dir",
            FIELD / "target",
        ],
        cwd=CRATE,
        check=True,
    )


def verify(ids, groups, tag):
    paths = [path for g in groups for path in inputs(g)]
    lengths = np.asarray(
        [len(s.encode()) for p in paths for s in json.loads(p.read_bytes())]
    )
    dest = CACHE / tag
    dest.mkdir(exist_ok=True, parents=True)
    sig = json.dumps(
        [groups, digest(EXE), [digest(p) for p in paths], METHODS], sort_keys=True
    )
    key = dest / "signature.json"
    if key.exists():
        assert key.read_text() == sig
    else:
        key.write_text(sig)
    for i in ids:
        file = dest / f"{i}.npz"
        if file.exists():
            continue
        print(tag, model(i), flush=True)
        original = np.load(OUT / tag / f"{i}.npz")
        # Validation includes the previous benchmark panels. Verify all
        # signed lookup changes there, without re-running the exact counter.
        y = original["y"]
        assert len(y) == len(lengths)
        m = json.loads((OUT / tag / "manifest.json").read_bytes())
        assert tuple(m["groups"]) == tuple(groups) and m["data"] == [
            digest(p) for p in paths
        ]
        target = {k: original[v] for k, v in PACKED.items()}
        target.update(five=original["five"])
        for name, (base, limit) in ROUTES.items():
            target[name] = np.where(lengths <= limit, y, original[base])
        result = {"lengths": lengths, "slices": original["slices"], "y": y}
        with energy.worker(str(EXE), paths, model(i)) as (_, n, call):
            assert n == len(y)
            for k, reference in target.items():
                z = np.asarray(call(k, 0), np.int64)
                np.testing.assert_array_equal(z, reference, err_msg=f"{tag} {i} {k}")
                result[k] = z
        # Restrict the more expensive full sampling alternatives to the
        # subset used for this diagnostic. Keep each row paired.
        np.savez(file, **result)


def collect():
    for tag in ("validation", "heldout", "by_size"):
        info = json.loads((OUT / tag / "manifest.json").read_bytes())
        verify(EXACT if tag != "by_size" else (0,), info["groups"], tag)
    paths = [p for g in GROUPS for p in inputs(g)]
    for i in EXACT:
        dest = CACHE / f"samples-{i}.npz"
        if dest.exists():
            continue
        reference = [base(g, i) for g in GROUPS]
        y = np.concatenate([d["y"] for d in reference])
        bounds = np.cumsum([0, *[len(d["y"]) for d in reference]])
        out = {"slices": bounds, "y": y}
        print("sampling", model(i), flush=True)
        with energy.worker(str(EXE), paths, model(i)) as (_, n, call):
            assert len(y) == n
            for k, flag in SAMPLES.items():
                z = np.asarray(call(k, 0), np.int64)
                fallback = np.asarray(call(flag, 0), bool)
                np.testing.assert_array_equal(z[fallback], y[fallback])
                out[k] = z
                out[flag] = fallback
        np.savez(dest, **out)


def base(g, i):
    return group_counts("heldout" if g.startswith("test_") else "validation", i, g)


def references(g, i):
    tag = "heldout" if g.startswith("test_") else "validation"
    d = base(g, i)
    j = json.loads((OUT / tag / "manifest.json").read_bytes())["groups"].index(g)
    with np.load(CACHE / tag / f"{i}.npz") as data:
        start, end = data["slices"][j : j + 2]
        for k in data.files:
            if k != "slices":
                d[k] = data[k][start:end]
    with np.load(CACHE / f"samples-{i}.npz") as data:
        k = GROUPS.index(g)
        a, b = data["slices"][k : k + 2]
        np.testing.assert_array_equal(d["y"], data["y"][a:b])
        for key in (*SAMPLES, *SAMPLES.values()):
            d[key] = data[key][a:b]
    return d


def summarize():
    rows = []
    for g in GROUPS:
        data = [references(g, i) for i in EXACT]
        y = np.stack([d["y"] for d in data])
        for k in METHODS:
            z = y if k == "regular" else np.stack([d[k] for d in data])
            if k in SAMPLES:
                flags = np.stack([d[SAMPLES[k]] for d in data])
            elif k in ROUTES:
                flags = np.stack([d["lengths"] <= ROUTES[k][1] for d in data])
            else:
                flags = np.full_like(y, k == "regular", dtype=bool)
            np.testing.assert_array_equal(y[flags], z[flags])
            for profile, ix in (("all", slice(None)), (PROFILES[0][0], slice(0, 1))):
                a = y[ix]
                pred = z[ix]
                exact = flags[ix]
                error = abs(pred - a).sum(axis=1)
                den = a.sum(axis=1)
                rows.append(
                    {
                        "group": g,
                        "method": k,
                        "profile": profile,
                        "evaluations": a.size,
                        "routed_to_exact_pct": round(100 * float(exact.mean()), 5),
                        "wape_on_estimated_only": round(
                            100
                            * float(abs(pred[~exact] - a[~exact]).sum())
                            / int(a[~exact].sum()),
                            5,
                        )
                        if a[~exact].sum()
                        else None,
                        "profiles_at_most5": int(np.sum(20 * error <= den)),
                        **metrics(a, pred),
                    }
                )
    write_csv("alternatives.csv", rows)


def times():
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    jobs = [(g, 0, METHODS) for g in GROUPS]
    timed(gate, OUT / "trials/alternatives", jobs, executable=EXE, lookup=references)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify", "time"))
    if not __debug__:
        raise RuntimeError("Use checks")
    mode = parser.parse_args().mode
    if mode == "verify":
        collect()
        summarize()
    elif mode == "build":
        build()
    else:
        times()
