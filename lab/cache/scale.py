"""First pass by input size with exact counting and both Tocolo samplers."""

import argparse
import json

import balance
import compare
import numpy as np
import pair_check
from application import GAP_MS
from build import PIN, digest
from cache_lab import HERE, LAB, PILOT, csv_out, export_core, json_out
from labels import SIZES, group_counts, inputs, oracle
from report import stats
from study import Study

SYNTHETIC = json.loads((HERE / "scale_inputs.json").read_bytes())
REAL = balance.inputs.LARGE
CRATE = LAB / "scale-worker"
EXE = CRATE / "target/release/cascade"
ROOT = LAB / "scale"
POOL = """
    rayon::ThreadPoolBuilder::new().num_threads(4).build_global().unwrap();
    assert_eq!(rayon::broadcast(|c| c.index()).len(),4);
"""
SMALL = """
        "sample1024" | "flag1024" => {
            let c = create();
            let options=SampleOptions {
                min_strata: 8, max_strata: 8, window_bytes: 128,
                ..SampleOptions::default()
            };
            let sample=|s:&str| c.estimate_sampled(s,options).unwrap();
            serve(args,&[
                ("sample1024",&|s|sample(s).tokens),
                ("flag1024",&|s|u64::from(sample(s).exact_fallback))
            ],start);
        }
"""


def path(g):
    if g in SYNTHETIC:
        (file,) = inputs(g)
        return file
    return balance.inputs.path(g)


STUDY = Study(
    ROOT,
    EXE,
    (*SYNTHETIC, *REAL),
    ("regular", "pair128", "segmented", "sample1024", "half", "compact", "sampled"),
    path,
    (),
    repeat=1,
    gap_ms=GAP_MS,
)


def build():
    export_core(CRATE, pair_check.source)
    src = (HERE / "compare.rs").read_text()
    before = "    let start = Instant::now();\n    match name {"
    marker = '        "compact" => {'
    assert src.count(before) == src.count(marker) == 1
    src = src.replace(before, POOL + before)
    compare.build(
        CRATE, src.replace(marker, SMALL + pair_check.BRANCH + marker), rayon=True
    )


def signature():
    assert balance.signature() == json.loads(
        (balance.ROOT / "manifest.json").read_bytes()
    )
    assert tuple(SYNTHETIC) == tuple(f"size{n}" for n in SIZES)
    assert all(digest(path(g)) == h for g, h in SYNTHETIC.items())
    return {
        "reference": PIN,
        "binary": digest(EXE),
        "eighth": digest(balance.ROOT / "manifest.json"),
        "methods": list(STUDY.methods),
        "groups": list(STUDY.groups),
        "files": [digest(path(g)) for g in STUDY.groups],
        "threads": 4,
        "gap_ms": STUDY.gap_ms,
    }


def score(spec):
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == spec
    else:
        json_out(manifest, spec)
    files = [path(g) for g in STUDY.groups]
    panels = [json.loads(p.read_bytes()) for p in files]
    edges = np.cumsum([0, *map(len, panels)])
    texts = [s for panel in panels for s in panel]
    lengths = np.array([len(s.encode()) for s in texts])
    chars = np.array(list(map(len, texts)))
    for j, n in enumerate(SIZES):
        size = lengths[edges[j] : edges[j + 1]]
        assert len(size) == 4 * max(3, min(128, (1 << 19) // n))
        assert n - 6 <= size.min() <= size.max() <= n
    rows = []
    for i in PILOT:
        archive = ROOT / f"{i}.npz"
        if archive.exists():
            with np.load(archive) as raw:
                data = dict(raw)
        else:
            count = oracle(i)
            y = np.array([count(s) for s in texts], dtype="i8")
            del count
            data = dict(y=y, edges=edges, **STUDY.predict(files, i))
            data["flag1024"] = pair_check.values(EXE, files, i, "flag1024")
        np.testing.assert_array_equal(data["edges"], edges)
        np.testing.assert_array_equal(data["regular"], data["y"])
        for k, f, minimum in (
            ("sampled", "fallback", 131076),
            ("sample1024", "flag1024", 4100),
        ):
            assert set(data[f]) <= {0, 1}
            fallback = data[f] == 1
            assert fallback[lengths < minimum].all()
            np.testing.assert_array_equal(data[k][fallback], data["y"][fallback])
        if not archive.exists():
            np.savez(archive, **data)
        data["bytes4"] = (lengths + 3) // 4
        data["chars4"] = (chars + 3) // 4
        for g, a, b in zip(STUDY.groups, edges[:-1], edges[1:], strict=True):
            if g in REAL:
                old = balance.STUDY.answers(i, g)
                for k in set(old).intersection(data):
                    np.testing.assert_array_equal(old[k], data[k][a:b])
            elif i == 0:
                old = group_counts("by_size", i, g)
                for k in ("y", "bytes4", "chars4", "sampled", "fallback"):
                    np.testing.assert_array_equal(old[k], data[k][a:b])
            for k in (*STUDY.methods, "bytes4", "chars4"):
                f = {"sample1024": "flag1024", "sampled": "fallback"}.get(k)
                rows.append(
                    dict(
                        group=g,
                        profile=i,
                        method=k,
                        n=int(b - a),
                        bytes=int(lengths[a:b].sum()),
                        exact_fallback=int(data[f][a:b].sum()) if f else "",
                        **stats(data["y"][a:b], data[k][a:b]),
                    )
                )
        print("verified", i, len(texts), flush=True)
    csv_out("scale_profiles.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "score", "first", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    op = p.parse_args().op
    if op == "build":
        build()
    else:
        spec = signature()
        if op in ("score", "report"):
            score(spec)
        if op in ("first", "report"):
            STUDY.run(False, op == "report", spec)
