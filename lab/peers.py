"""Offline comparisons to other estimators. Keep inputs and all third-party code under target/."""

import argparse
import ast
import functools
import hashlib
import json
import platform
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from profiles import PROFILES, ROOT
from tocolo_cost import LAB, MODES, local_wheels, measure, read, wape

TOOLS = ROOT / "target/tools/peers"
OUT = LAB / "peers"
SOURCES = {"english": "english", "multilingual": "external", "long": "long"}
# Sensitivity check only. Select one pool by broad workload, never by score.
POOLS = {
    "english": ("prose", "brief", "writing"),
    "multilingual": ("translated", "messages", "language"),
    "long": ("rust", "technical"),
}
# Light profile -> name used by token-calibrator and ToCount.
TARGETS = {
    "o200k": ("gpt-4o", "TIKTOKEN_O200K"),
    "cl100k": ("gpt-4", "TIKTOKEN_CL100K"),
    "llama3": ("llama-3.1-8b", "LLAMA_3_1"),
    "kimi": ("kimi-k2", None),
}
CALIBRATOR = "ef0e5485c27ec050e6b6f0111d44ddd74df1bed7"
GO_SRC = "github.com/infinigence/tokenestimate@v0.1.0"
HASHES = {
    "tokenestimate-v0.1.0.zip": "43a2f6b70c1bd80da89a3d311286e75c70dc944ba821146642f08720b34cc48f",
    "tocount-v0.5.tar.gz": "8f04cd4c342632d902874eb8a3aa4925869063f70e11ce97b2090b022a0d23f0",
    "kimi-k2.tiktoken": "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
    "tokenization_kimi.py": "b52cbff687ee5b32c8c0551da9974c678d39be0f3c890d53727888557b850c1f",
}
# Ignore the tarball's branch/commit directory name and compression settings.
CAL_TREE = "f61928fb81570098caee7358a67f9e5447d8d7326e2c52118b8f8a96830be4bf"


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n")


def stage(directory):
    for name, digest in HASHES.items():
        check(TOOLS / name, digest)
    with tarfile.open(TOOLS / "token-calibrator-1.0.1.tar.gz") as archive:
        if archive.pax_headers.get("comment") != CALIBRATOR:
            raise ValueError("Expected the pinned token-calibrator commit")
        archive.extractall(directory, filter="data")
    (src,) = directory.glob("token-calibrator-*")
    digest = hashlib.sha256()
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        digest.update(path.relative_to(src).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != CAL_TREE:
        raise ValueError("Unexpected token-calibrator sources")
    src.rename(directory / "calibrator")
    with tarfile.open(TOOLS / "tocount-v0.5.tar.gz") as archive:
        archive.extractall(directory, filter="data")
    with zipfile.ZipFile(TOOLS / "tokenestimate-v0.1.0.zip") as archive:
        archive.extractall(directory)
    sys.path[:0] = [
        str(directory / "calibrator/python/src"),
        str(directory / "tocount-0.5"),
    ]


def kimi():
    """Load only the ordinary-text pattern and BPE ranks, without executing remote model code."""
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    parsed = ast.parse((TOOLS / "tokenization_kimi.py").read_bytes())
    (pattern,) = [
        ast.literal_eval(n.value.args[0])
        for n in ast.walk(parsed)
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == "pat_str" for t in n.targets)
    ]
    return tiktoken.Encoding(
        "kimi-k2",
        pat_str="|".join(pattern),
        mergeable_ranks=load_tiktoken_bpe(str(TOOLS / "kimi-k2.tiktoken")),
        special_tokens={},
    )


def summaries(pred, labels, balanced):
    errors = [p - y for p, y in zip(pred, labels, strict=True)]
    return {
        "wape": wape(pred, labels),
        "mae": sum(map(abs, errors)) / len(labels),
        "bias": sum(errors) / sum(labels),
        "zero": sum(p == 0 and y > 0 for p, y in zip(pred, labels, strict=True)),
        "closer": sum(
            abs(e) < abs(b - y)
            for e, b, y in zip(errors, balanced, labels, strict=True)
        ),
        "ties": sum(
            abs(e) == abs(b - y)
            for e, b, y in zip(errors, balanced, labels, strict=True)
        ),
    }


def functions(profile, matrices):
    import tocolo_light as light
    from tocount import TextEstimator, estimate_text_tokens
    from token_calibrator import BUILTIN_TOKEN_RATES, TokenEstimator

    model, linear = TARGETS[profile]
    shipped, learned = TokenEstimator(), TokenEstimator(matrices)
    assert learned.has(model) and not shipped.has(model)
    assert (model in BUILTIN_TOKEN_RATES) == (profile != "kimi")
    operations = {
        "chars4": None,
        **{m: light.Estimator(profile, m).tokens for m in MODES},
        "stock": functools.partial(shipped.estimate, model),
        "fit": functools.partial(learned.estimate, model),
    }
    if linear:
        group = getattr(TextEstimator, linear)
        operations["english"] = functools.partial(
            estimate_text_tokens, estimator=group.LINEAR_ENGLISH
        )
        operations["all"] = functools.partial(
            estimate_text_tokens, estimator=group.LINEAR_ALL
        )
    if profile == "o200k":
        from tocount.tiktoken_o200k import linear_tokens_estimator_english

        operations["direct"] = linear_tokens_estimator_english
        operations["universal"] = estimate_text_tokens
    return operations


def prepare():
    import tiktoken
    from tocount import __version__
    from token_calibrator import TokenCalibrator, TokenEstimator

    assert __version__ == "0.5"
    enc = kimi()
    cols = {k: [p[0] for p in PROFILES].index(k) for k in TARGETS}
    raw = (LAB / "train/groups.json").read_bytes()
    check(
        LAB / "train/groups.json",
        json.loads((ROOT / "docs/datasets.json").read_bytes())["corpora"]["train"][
            "groups"
        ],
    )
    training = [
        (doc, row, group[1])
        for doc, row, group in zip(*read("train"), json.loads(raw), strict=True)
        if group[0] == "fit"
    ]
    assert len(training) == 33030
    used = {doc for doc, _, _ in training}
    models = {}
    specialist = {s: {} for s in SOURCES}
    for name, (model, _) in TARGETS.items():
        coach = TokenCalibrator()
        specialists = {s: TokenCalibrator() for s in SOURCES}
        for doc, row, kind in training:
            count = len(enc.encode_ordinary(doc)) if name == "kimi" else row[cols[name]]
            coach.observe(doc, count)
            for source, kinds in POOLS.items():
                if kind in kinds:
                    specialists[source].observe(doc, count)
        models[model] = coach.to_matrix()
        for s in SOURCES:
            specialist[s][model] = specialists[s].to_matrix()
        print("Observed", name, len(training), flush=True)
    write(OUT / "matrices.json", models)
    report = {"train": len(training), "tiktoken": tiktoken.__version__, "sets": {}}
    for name, source in SOURCES.items():
        texts, rows = read(source)
        assert not used.intersection(texts)
        write(OUT / f"{name}.json", texts)
        panel = report["sets"][name] = {
            "texts": len(texts),
            "targets": {},
            "domain_fit": sum(g in POOLS[name] for _, _, g in training),
        }
        local = TokenEstimator(specialist[name])
        for profile, column in cols.items():
            labels = [r[column] for r in rows]
            if profile == "kimi":
                assert [len(enc.encode_ordinary(t)) for t in texts] == labels
            counts = {"reference": labels}
            for key, f in functions(profile, models).items():
                counts[key] = [f(t) if f else (len(t) + 3) // 4 for t in texts]
            if profile == "o200k":
                assert counts["direct"] == counts["english"]
            model = TARGETS[profile][0]
            assert local.has(model)
            counts["domain"] = [local.estimate(model, t) for t in texts]
            write(OUT / f"{name}-{profile}.json", counts)
            accuracy = {
                k: summaries(v, labels, counts["balanced"])
                for k, v in counts.items()
                if k != "reference"
            }
            panel["targets"][profile] = accuracy
            print(
                name,
                profile,
                {k: round(100 * v["wape"], 2) for k, v in accuracy.items()},
                flush=True,
            )
    write(OUT / "scores.json", report)


def python_bench():
    import tocolo_light as light

    assert light._accelerator is not None
    matrices = json.loads((OUT / "matrices.json").read_bytes())
    data = {"version": platform.python_version(), "sets": {}}
    for name, source in SOURCES.items():
        texts, _ = read(source)
        expectations = json.loads((OUT / f"{name}-o200k.json").read_bytes())
        operations = functions("o200k", matrices)
        for k, fn in operations.items():
            if fn:
                assert [fn(t) for t in texts] == expectations[k]
        times = data["sets"][name] = measure(texts, operations)
        print(name, {k: round(t["wall_ns"]) for k, t in times.items()}, flush=True)
    write(OUT / "python.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "python", "compiled", "diagnostics"]
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with local_wheels(), tempfile.TemporaryDirectory(dir=OUT) as tmp:
        stage(Path(tmp))
        if args.action == "prepare":
            prepare()
        elif args.action == "python":
            python_bench()
        elif args.action == "diagnostics":
            from peers_compiled import diagnostics

            diagnostics(Path(tmp))
        else:
            from peers_compiled import run

            run(Path(tmp))
