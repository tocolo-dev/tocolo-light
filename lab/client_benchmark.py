"""Measure current Rust candidates from real Python and Node processes on two panels."""

import argparse
import array
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import app_peers
import bridge_benchmark as bridge
import confirm_benchmark
import document_benchmark
import machine_preview
from boundary_labels import OUT
from boundary_report import export, validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, put, worker
from energy_report import errors, timing
from panel_references import CURRENT
from panel_references import model as route
from profiles import BASE, PROFILES, ROOT

DIR = OUT / "clients"
NATIVE = DIR / "bindings/native"
REPORT = ROOT / "docs/clients.json"
SAVED = DIR / "validation.json"
GROUPS = {"confirm": confirm_benchmark, "documents": document_benchmark}
RUNTIME = {
    "python": (
        CURRENT,
        (
            "chars4",
            "bytes4",
            "fast",
            "balanced",
            "fast_bytes",
            "balanced_bytes",
            "decode_length",
            "decode_fast",
        ),
    ),
    "node": (
        CURRENT,
        (
            "units4",
            "bytes4",
            "fast",
            "balanced",
            "fast_bytes",
            "balanced_bytes",
            "resident_fast",
            "resident_balanced",
        ),
    ),
    **{"peer_" + k: v for k, v in app_peers.METHODS.items()},
}
RUST = ("bytes4", "chars4", "next_fast", "next_balanced", "regular", "sampled")


def inputs(group):
    return GROUPS[group].paths(group)


def build():
    from bridge_benchmark import KIT, replace

    # Reuse the actual generated Rust sources and the same ABI adapters
    # as the revised preview. Only the method label and parameters change.
    candidate = machine_preview.prepare(0)
    source = ROOT / "bindings/native"
    cargo = replace(
        (source / "Cargo.toml").read_text(),
        [('path = "../.."', f"path = {json.dumps(str(candidate / 'light'))}")],
    )
    profile = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    put(
        NATIVE / "Cargo.toml",
        (cargo + "\n[workspace]\n[profile.release]" + profile).encode(),
    )
    put(NATIVE / "build.rs", (source / "build.rs").read_bytes())
    lib = bridge.rust((source / "src/lib.rs").read_text())
    lib = replace(
        lib, [("pub mod preview;", '#[path = "revised.rs"]\npub mod preview;')]
    )
    put(NATIVE / "src/lib.rs", lib.encode())
    for key in ("preview.rs", "revised.rs", "corrected.bin", "extra.bin"):
        put(NATIVE / "src" / key, (candidate / "src" / key).read_bytes())
    dest = NATIVE / "target"
    for opts in (
        ["--release"],
        ["--profile", "wasm", "--target", "wasm32-unknown-unknown"],
    ):
        env = dict(os.environ, CARGO_TARGET_DIR=str(dest))
        if "--target" in opts:
            env["RUSTFLAGS"] = "-C link-arg=--export=__heap_base"
        subprocess.run(
            ["cargo", "build", "--offline", *opts], cwd=NATIVE, check=True, env=env
        )

    sys.path.insert(0, str(ROOT / "scripts"))
    import package

    package.TARGET = dest

    def stamp(s):
        assert "light-preview-" in s
        return s.replace("light-preview-", machine_preview.LABEL)

    py = ROOT / "bindings/python/tocolo_light/__init__.py"
    put(
        DIR / KIT / "__init__.py", stamp(bridge.python_adapter(py.read_text())).encode()
    )
    put(DIR / KIT / package.LIB, (dest / "release" / package.LIB).read_bytes())
    put(DIR / KIT / "_accelerator.abi3.so", package.accelerator())
    put(
        DIR / "core.wasm",
        (dest / "wasm32-unknown-unknown/wasm/tocolo_light.wasm").read_bytes(),
    )
    js = ROOT / "bindings/js"
    code = (js / "node.js").read_text() + (js / "engine.js").read_text()
    put(DIR / "engine.mjs", stamp(bridge.javascript_adapter(code)).encode())
    for key, exe, file, old, new in (
        (
            "python",
            sys.executable,
            "bridge_python.py",
            'Path(__file__).resolve().parents[1] / "target/lab/boundary/bridge"',
            "Path(__file__).resolve().parent",
        ),
        (
            "node",
            shutil.which("node"),
            "bridge_node.mjs",
            '"../target/lab/boundary/bridge/"',
            '"./"',
        ),
    ):
        text = stamp((ROOT / "lab" / file).read_text())
        put(DIR / file, replace(text, [(old, new)]).encode())
        cmd = shlex.join([str(exe), str(DIR / file)])
        put(DIR / key, ("#!/bin/sh\nexec " + cmd + ' "$@"\n').encode())
        (DIR / key).chmod(0o755)


def snapshot():
    work = (
        "core.wasm",
        "engine.mjs",
        "bridge_node.mjs",
        "bridge_python.py",
        "tocolo_light_preview/__init__.py",
        "tocolo_light_preview/_accelerator.abi3.so",
        "tocolo_light_preview/libtocolo_light.dylib",
    )
    sources = (
        "app_peers.py",
        "app_peer.py",
        "app_peer.go",
        "energy_tokenx.mjs",
        "client_benchmark.py",
        "bridge_benchmark.py",
        "energy.py",
        "energy_report.py",
    )
    return {
        "reference": BASE,
        "model": CURRENT,
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "parameters": machine_preview.verify(0),
        "peers": app_peers.fingerprints(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "go": subprocess.check_output(["go", "version"], text=True).strip(),
        "adapters": {
            k: {"sha256": digest(DIR / k), "bytes": (DIR / k).stat().st_size}
            for k in work
        },
        "sources": {k: digest(ROOT / "lab" / k) for k in sources},
        "rust": {
            k: digest(s.NATIVE / "target/release/v2-benchmark")
            for k, s in GROUPS.items()
        },
        "inputs": {g: {p.name: digest(p) for p in inputs(g)} for g in GROUPS},
    }


def control(group, i, snap):
    suite = GROUPS[group]
    saved = json.loads(suite.FROZEN.read_bytes())
    assert saved["executable"] == snap["rust"][group]
    info = json.loads(suite.runfile(group, i, 0).read_bytes())
    validate(
        info,
        group,
        "exact:" + route(i),
        0,
        snap["inputs"][group],
        saved["parameters"][PROFILES[i][0]],
        suite.timed(group),
    )
    assert info["executable"] == saved["executable"]
    raw = suite.DIR / f"truth-{i}.bin"
    labels = array.array("I")
    labels.frombytes(raw.read_bytes())
    if sys.byteorder == "big":
        labels.byteswap()
    assert list(labels) == info["counts"]["regular"]
    return info["counts"]


def test():
    snap = snapshot()
    for group in GROUPS:
        rust = control(group, 0, snap)
        for key in ("python", "node"):
            target, ops = RUNTIME[key]
            with worker(str(DIR / key), inputs(group), target) as (_, n, send):
                assert n == len(rust["regular"]) and send("verify", 0)
                for op in ops:
                    want = expected(op, rust, group)
                    assert send(op, 0) == want, (group, key, op)
            print("Verified", key, group, n, flush=True)
    return snap


def expected(op, rust, group):
    if op == "units4":
        texts = json.loads(inputs(group)[0].read_bytes())
        return [(len(s.encode("utf-16-le")) + 7) // 8 for s in texts]
    if op in ("chars4", "decode_length"):
        return rust["chars4"]
    if op == "bytes4":
        return rust["bytes4"]
    return rust["next_fast" if "fast" in op else "next_balanced"]


def runfile(group, key, index):
    return DIR / f"{group}-{key}-{index}.json"


def measure(snap, resume):
    read = meter()
    with tempfile.TemporaryDirectory(dir=DIR) as tmp:
        peers = app_peers.programs(Path(tmp))
        run = {
            **{k: str(DIR / k) for k in ("python", "node")},
            **{"peer_" + k: v for k, v in peers.items()},
        }
        for j in range(PROCESSES):
            jobs = [(g, k) for g in GROUPS for k in RUNTIME]
            for group, key in jobs[j:] + jobs[:j]:
                file = runfile(group, key, j)
                model, ops = RUNTIME[key]
                if resume and file.exists():
                    validate(
                        json.loads(file.read_bytes()),
                        group,
                        model,
                        j,
                        snap["inputs"][group],
                        snap,
                        ops,
                    )
                    continue
                r = observe(
                    group, run[key], j, read, ROUNDS, MILLIS, inputs(group), ops, model
                )
                r["tables"] = snap
                put(file, json.dumps(r).encode())
    assert snapshot() == snap


def report(snap):
    results = {}
    for g in GROUPS:
        base = json.loads((ROOT / "docs" / (g + ".json")).read_bytes())
        assert base["timing_protocol"]["executable"] == snap["rust"][g]
        rows = {}
        for family, i in (("o200k", 0), ("kimi", 15)):
            rust = control(g, i, snap)
            truth = rust["regular"]
            ref = base["timings"][g][family]
            assert ref["files"] == snap["inputs"][g]
            rows["rust_" + family] = {op: ref["methods"][op] for op in RUST}
            for key, (model, ops) in RUNTIME.items():
                if (key == "peer_go") != (i == 15):
                    continue
                runs = [
                    json.loads(runfile(g, key, j).read_bytes())
                    for j in range(PROCESSES)
                ]
                values = runs[0]["counts"]
                for j, row in enumerate(runs):
                    validate(row, g, model, j, snap["inputs"][g], snap, ops)
                    assert row["counts"] == values
                rows[key] = {}
                for op, z in values.items():
                    if not key.startswith("peer_") or op in ("chars4", "bytes4"):
                        assert z == expected(op, rust, g), (key, op)
                    info = timing(runs, op, len(truth), sum(truth))
                    info.update(errors(truth, z))
                    diffs = [
                        abs(a - y) - abs(b - y)
                        for a, b, y in zip(z, rust["next_balanced"], truth, strict=True)
                    ]
                    info["closer_than_balanced"] = sum(d < 0 for d in diffs)
                    info["tied_with_balanced"] = diffs.count(0)
                    info["further_than_balanced"] = sum(d > 0 for d in diffs)
                    rows[key][op] = info
        results[g] = rows
    return {**snap, "results": results}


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
            export(SAVED, test(), args.check)
        else:
            recorded = json.loads(SAVED.read_bytes())
            assert snapshot() == recorded
            if task == "measure":
                measure(recorded, args.resume)
            else:
                export(REPORT, report(recorded), args.check)
