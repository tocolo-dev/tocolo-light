"""Transfer stress tests on older Light evaluation corpora. No parameter fitting."""

import argparse
import ast
import json
from concurrent.futures import ThreadPoolExecutor

import adapt_budget as packs
import adapt_inputs as inputs
import adapt_worker as rust
import agent_counts as ac
import numpy as np
from build import digest, verify_export
from cache_lab import PROJECT, csv_out, json_out
from labels import DATA
from residual_cases import pin
from traces import HERE, REPORT
from truth import MODELS

SUITES = {
    "flores6": "language_benchmark.py",
    "paragraphs7": "world_references.py",
    "documents17": "document_references.py",
}
METHODS = (
    "regular",
    "sampled",
    "pair",
    "fit_pair",
    "scan",
    "fit_scan",
    "fixed2",
    "legacy",
    "bytes4",
    "chars4",
)
MANIFEST = HERE / "adapt_domains.json"
OUT = inputs.OUT / "domains"


def source(name):
    # Reuse immutable file checksums from the original Light experiments
    # without importing or running another benchmark.
    path = PROJECT / "lab" / SUITES[name]
    values = [
        n.value
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "PINNED" for t in n.targets)
    ]
    assert len(values) == 1
    base = DATA / "target/lab/v2" / name
    hashes = ast.literal_eval(values[0])
    for file, h in hashes.items():
        assert digest(base / file) == h
    assert digest(base / "methods.tsv") == digest(
        DATA / "target/lab/v2/policy19/methods.tsv"
    )
    with (base / "texts.jsonl").open() as f:
        strings = list(map(json.loads, f))
    groups = inputs.read(base / "groups.json")
    assert len(groups) == len(strings)
    # This study concerns long inputs. Use only multi-sentence FLORES
    # records, complete WiLI paragraphs and unedited LongBench contexts.
    keep = [
        j
        for j, ((tag, kind, _), s) in enumerate(zip(groups, strings, strict=True))
        if len(s.encode()) > 512 and (name != "flores6" or kind == "joined")
    ]
    assert all(r[0] == name for r in groups)
    picked = [strings[j] for j in keep]
    labels = [str(groups[j][1 if name == "documents17" else 2]) for j in keep]
    raw = np.loadtxt(base / "labels.tsv", usecols=MODELS, dtype="i8")
    assert raw.shape == (len(groups), len(MODELS))
    y = raw[keep]
    assert (y > 0).all()
    path = OUT / (name + ".json")
    # The private protocol requires two nonempty pieces. The "whole"
    # operation always presents a single preassembled UTF-8 string.
    json_out(path, [[[t[:1], t[1:]], 0] for t in picked])
    specs = {
        "original": hashes,
        "kept": len(keep),
        "bytes": sum(len(t.encode()) for t in picked),
        "groups": len(set(labels)),
        "text": digest(path),
    }
    return specs, path, np.asarray(labels), y


def prepare():
    info = {k: source(k)[0] for k in SUITES}
    pin(MANIFEST, {"packs": digest(packs.SELECTED), "suites": info})
    for k, v in info.items():
        print(k, v["kept"], v["groups"], v["bytes"], flush=True)


def report(name, jobs, score):
    spec, path, tags, y = source(name)
    frozen = inputs.read(MANIFEST)
    assert frozen["suites"][name] == spec and frozen["packs"] == digest(packs.SELECTED)

    def predict(index):
        j, i = index
        file = OUT / f"{name}-{i}.json"
        meta = {
            "worker": digest(rust.EXE),
            "study": digest(MANIFEST),
            "profile": i,
            "methods": list(METHODS),
        }
        if score:
            estimates = {}
            for k in METHODS:
                with rust.worker(i, k, path) as (_, n, cmd):
                    assert n == len(y) and cmd("whole", 1) > 0
                    estimates[k] = cmd("values", 0)[:n]
                if k == "regular":
                    np.testing.assert_array_equal(
                        estimates[k], y[:, j], err_msg=f"{name}/{i}"
                    )
            json_out(file, {"meta": meta, "counts": estimates})
        saved = inputs.read(file)
        assert saved["meta"] == meta
        counts = saved["counts"]
        assert set(counts) == set(METHODS)
        np.testing.assert_array_equal(counts["regular"], y[:, j])
        groups = []
        for group in ["all", *sorted(set(tags))]:
            where = (
                np.arange(len(y)) if group == "all" else np.flatnonzero(tags == group)
            )
            target = y[where, j]
            for k in METHODS:
                p = np.asarray(counts[k])[where]
                assert (p > 0).all()
                groups.append(
                    {
                        "suite": name,
                        "group": group,
                        "profile": i,
                        "method": k,
                        "abs_error": int(abs(target - p).sum()),
                        "signed_error": int((p - target).sum()),
                        **ac.stats(target, p),
                    }
                )
        print("verified", name, i, len(y), flush=True)
        return groups

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = [r for batch in pool.map(predict, enumerate(MODELS)) for r in batch]
    csv_out(name + ".csv", rows, REPORT / "domains")
    return [r for r in rows if r["group"] == "all"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("prepare", "score", "report"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    verify_export()
    rust.check()
    assert packs.metadata() == inputs.read(packs.SELECTED)
    if args.op == "prepare":
        prepare()
    else:
        rows = [
            r for suite in SUITES for r in report(suite, args.jobs, args.op == "score")
        ]
        csv_out("summary.csv", rows, REPORT / "domains")
