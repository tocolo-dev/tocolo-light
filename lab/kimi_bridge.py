"""A Kimi comparison in Go, with full input validation kept explicit."""

import argparse
import json
import os
import shlex
import subprocess
import zipfile

import bridge_benchmark as bridge
import field_benchmark as field
import preview
import transfer_benchmark as mixed
from app_peers import fingerprints
from boundary_labels import OUT
from boundary_report import export, validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, put, worker
from energy_report import errors, timing
from field_benchmark import paths
from panel_references import model, reference
from peers import GO_SRC, HASHES, TOOLS, check
from profiles import BASE, PROFILES, ROOT

DIR = OUT / "go-kimi"
NATIVE = DIR / "bindings/native"
LIB = NATIVE / "target/release/libtocolo_light.dylib"
GO = DIR / "go"
EXE = GO / "counter"
SAVED = DIR / "validation.json"
REPORT = ROOT / "docs/kimi.json"
KIMI = next(i for i, p in enumerate(PROFILES) if p[0] == "kimi")
GROUPS = ("field", "transfer", "128000")
OPS = (
    "bytes4",
    "chars4",
    "estimate",
    "sample",
    *(
        f"{key}_{mode}"
        for mode in ("fast", "balanced")
        for key in ("go", "scalar", "validate", "reuse")
    ),
)
RUST = ("bytes4", "chars4", "new_fast", "new_balanced", "regular", "sampled")
CONTROL = field.NATIVE / "target/release/v2-benchmark"


def native():
    # Adapt the previous bridge's single-family filter. Preserve this
    # family's real numeric ID so resolution and name lookup agree.
    assert KIMI == 15
    core = preview.core(NATIVE, revised=True)
    source = ROOT / "bindings/native"
    cargo = bridge.replace(
        (source / "Cargo.toml").read_text(),
        [('path = "../.."', f"path = {json.dumps(str(core))}")],
    )
    release = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    put(
        NATIVE / "Cargo.toml",
        (cargo + "\n[workspace]\n[profile.release]" + release).encode(),
    )
    put(NATIVE / "build.rs", (source / "build.rs").read_bytes())
    lib = bridge.rust((source / "src/lib.rs").read_text())
    lib = bridge.replace(
        lib,
        (
            ("pub mod preview;", '#[path = "revised.rs"]\npub mod preview;'),
            ("|_| id == 0", "|_| id == 15"),
            ("if f.index() == 0 => 0", "if f.index() == 15 => 15"),
            ("|f| f.index() == 0", "|f| f.index() == 15"),
        ),
    )
    put(NATIVE / "src/lib.rs", lib.encode())
    for name in ("preview.rs", "revised.rs"):
        put(NATIVE / "src" / name, (ROOT / "lab" / name).read_bytes())
    for name, path in preview.filenames(KIMI, revised=True).items():
        put(NATIVE / "src" / name, path.read_bytes())
    env = dict(os.environ, CARGO_TARGET_DIR=str(NATIVE / "target"))
    for args in (
        ("build", "--release"),
        ("clippy", "--locked", "--release", "--", "-D", "warnings"),
    ):
        subprocess.run(
            ["cargo", args[0], "--offline", *args[1:]], cwd=NATIVE, check=True, env=env
        )
    assert LIB.is_file()


def build():
    preview.verify(KIMI, revised=True)
    native()
    src = ROOT / "bindings/go"
    put(GO / "light/tocolo_light.h", (src / "tocolo_light.h").read_bytes())
    # Mirror the unmodified count method. Only Fast and Balanced are built.
    wrapper = (src / "light.go").read_text().split("// Estimate also reports")[0]
    wrapper = bridge.replace(
        wrapper,
        (
            ("mode > Tiny", "mode > Fast"),
            (
                "Its zero value uses o200k and Balanced.",
                "Use New to select the Kimi family.",
            ),
            ('Method        = "tocolo-light-v1"', 'Method        = "light-revised"'),
        ),
    )
    put(GO / "light/light.go", wrapper.encode())
    for name in ("main.go", "light/scalar.go"):
        put(GO / name, (ROOT / "lab/kimi" / name).read_bytes())
    name = "tokenestimate-v0.1.0.zip"
    check(TOOLS / name, HASHES[name])
    with zipfile.ZipFile(TOOLS / name) as archive:
        archive.extractall(GO)
    module = "github.com/infinigence/tokenestimate"
    put(
        GO / "go.mod",
        (
            "module application\n\ngo 1.23.11\n"
            f"require {module} v0.1.0\nreplace {module} => ./{GO_SRC}\n"
        ).encode(),
    )
    env = dict(
        os.environ,
        GOCACHE=str(ROOT / "target/check/go-cache"),
        GOWORK="off",
        GOENV="off",
        GOPROXY="off",
        GOTOOLCHAIN="local",
        CGO_ENABLED="1",
        CGO_LDFLAGS=shlex.join([f"-L{LIB.parent}", f"-Wl,-rpath,{LIB.parent}"]),
    )
    for cmd in (
        ["go", "vet", "-mod=readonly", ".", "./light"],
        ["go", "build", "-mod=readonly", "-o", EXE, "."],
    ):
        subprocess.run(cmd, check=True, cwd=GO, env=env)


def fingerprint():
    prior = field.check_frozen()
    assert digest(CONTROL) == prior["executable"]
    return {
        "go": subprocess.check_output(["go", "version"], text=True).strip(),
        "executable": digest(EXE),
        "dylib": digest(LIB),
        "rust_worker": prior["executable"],
        "preview": preview.verify(KIMI, revised=True),
        "peer": fingerprints()["go"],
        "sources": {
            k: digest(ROOT / "lab" / k)
            for k in ("kimi_bridge.py", "kimi/main.go", "kimi/light/scalar.go")
        },
    }


def pieces(text):
    """Apply Kimi's scalar windows and run boundaries before ordinary BPE."""
    if len(text) <= 25_000:
        yield text
        return
    for start in range(0, len(text), 400_000):
        window = text[start : start + 400_000]
        # A transition resets the consecutive-character count. Only the
        # length limit causes a cut. Neither test uses a UTF-8 byte length.
        segment = run = 0
        last = None
        for pos, char in enumerate(window):
            space = char.isspace()
            if last != space:
                last = space
                run = pos
            elif pos - run == 25_000:
                yield window[segment:pos]
                segment = run = pos
        yield window[segment:]


def setup():
    check(TOOLS / "tokenization_kimi.py", HASHES["tokenization_kimi.py"])
    methods = (field.SOURCE / "methods.tsv").read_text().splitlines()
    engine, count = reference(KIMI, methods[KIMI].split("\t")[-1])
    info = {
        "reference": BASE,
        "build": fingerprint(),
        "independent": engine,
        "definition": HASHES["tokenization_kimi.py"],
        "checks": {},
    }
    for g in GROUPS:
        inputs = paths(g)
        texts = [s for p in inputs for s in json.loads(p.read_bytes())]
        truth = []
        gaps = []
        for s in texts:
            chunks = list(pieces(s))
            assert "".join(chunks) == s
            n = sum(count(part) for part in chunks)
            truth.append(n)
            gaps.append(n - count(s) if len(chunks) > 1 else 0)
        with worker(str(CONTROL), inputs, "exact:" + model(KIMI)) as (_, n, query):
            assert len(texts) == n and query("verify", 0)
            baseline = {k: query(k, 0) for k in RUST}
            assert baseline["regular"] == truth
        with worker(str(EXE), inputs, "kimi") as (_, n, query):
            assert len(texts) == n and query("verify", 0)
            go = {k: query(k, 0) for k in OPS}
            allocations = query("allocations", 0)
        for mode in ("fast", "balanced"):
            for impl in ("go", "scalar", "validate", "reuse"):
                assert go[f"{impl}_{mode}"] == baseline[f"new_{mode}"]
        for k in ("bytes4", "chars4"):
            assert go[k] == baseline[k]
        if g in ("field", "transfer"):
            previous = field.DIR if g == "field" else mixed.DIR
            op = json.loads((previous / "peers-go-0.json").read_bytes())
            for key, pred in op["counts"].items():
                assert go[key] == pred
        file = DIR / f"counts-{g}.json"
        put(file, json.dumps({"go": go, "rust": baseline}).encode())
        info["checks"][g] = {
            "texts": len(texts),
            "bytes": sum(len(s.encode()) for s in texts),
            "inputs": {p.name: digest(p) for p in inputs},
            "counts": digest(file),
            "go_allocations": allocations,
            "ordinary_bpe_differences": sum(g != 0 for g in gaps),
            "ordinary_bpe_absolute_gap": sum(map(abs, gaps)),
            "ordinary_bpe_peak_gap": max(map(abs, gaps)),
        }
        print(g, len(texts), allocations, flush=True)
    return info


def runfile(g, runtime, j):
    return DIR / f"{g}-{runtime}-{j}.json"


def result(info, measure, resume):
    assert fingerprint() == info["build"]
    if measure:
        read = meter()
    jobs = [(g, r) for g in GROUPS for r in ("rust", "go")]
    for j in range(PROCESSES):
        for g, runtime in jobs[:: (-1 if j % 2 else 1)]:
            path = runfile(g, runtime, j)
            if runtime == "go":
                exe, route, ops = EXE, "kimi", OPS
            else:
                exe, route, ops = CONTROL, "exact:" + model(KIMI), RUST
            if measure and not (resume and path.exists()):
                run = observe(
                    g, str(exe), j, read, ROUNDS, MILLIS, paths(g), ops, route
                )
                run["tables"] = info["build"]
                put(path, json.dumps(run).encode())
            run = json.loads(path.read_bytes())
            checks = info["checks"][g]
            validate(run, g, route, j, checks["inputs"], info["build"], ops)
            assert run["files"] == {p.name: digest(p) for p in paths(g)}
            expected = DIR / f"counts-{g}.json"
            assert digest(expected) == checks["counts"]
            assert run["counts"] == json.loads(expected.read_bytes())[runtime]
    assert fingerprint() == info["build"]
    output = {}
    for g, runtime in jobs:
        rows = [
            json.loads(runfile(g, runtime, j).read_bytes()) for j in range(PROCESSES)
        ]
        values = json.loads((DIR / f"counts-{g}.json").read_bytes())
        truth = values["rust"]["regular"]
        output.setdefault(g, {})[runtime] = {
            key: {**errors(truth, pred), **timing(rows, key, len(truth), sum(truth))}
            for key, pred in values[runtime].items()
        }
    return {**info, "results": output}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("build", "test", "measure", "report"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        if task == "build":
            build()
        elif task == "test":
            export(SAVED, setup(), args.check)
        else:
            info = json.loads(SAVED.read_bytes())
            data = result(info, task == "measure", args.resume)
            if task == "report":
                export(REPORT, data, args.check)
