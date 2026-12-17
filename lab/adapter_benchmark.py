"""Compare v2 at the Python and JS boundary without changing distributed packages."""

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys

from boundary_labels import OUT
from boundary_report import export, validate
from energy import BASE, MILLIS, PROCESSES, ROUNDS, digest, meter, observe, put
from energy_report import errors, timing
from panel_benchmark import path, paths
from panel_references import CURRENT, NAMES
from profiles import ROOT

DIR = OUT / "adapters"
NATIVE = DIR / "bindings/native"
REPORT = ROOT / "docs/adapters.json"
ASSETS = ("src/v2/fast.bin", "src/v2/context.bin", "src/v2/runs.bin")
OPS = {
    "python": (
        "bytes4",
        "chars4",
        "fast",
        "balanced",
        "fast_bytes",
        "ctypes_fast",
        "decode_fast",
        "decode_length",
        "py_fast_bytes",
        "py_fast_text",
    ),
    "node": (
        "bytes4",
        "units4",
        "fast",
        "balanced",
        "fast_bytes",
        "resident_fast",
        "encode_length",
        "js_fast_bytes",
        "js_fast_text",
    ),
}


def build():
    # Compile a private copy with precisely one change to its Rust imports.
    # Only the token count is exposed to these lab workers.
    src = ROOT / "bindings/native"
    manifest = (
        (src / "Cargo.toml")
        .read_text()
        .replace('path = "../.."', f"path = {json.dumps(str(ROOT))}")
    )
    profile = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    put(
        NATIVE / "Cargo.toml",
        (manifest + "\n[workspace]\n[profile.release]" + profile).encode(),
    )
    put(NATIVE / "build.rs", (src / "build.rs").read_bytes())
    code = (src / "src/lib.rs").read_text()
    old = "use light::{Estimator, Family, Mode};"
    assert code.count(old) == 1
    put(
        NATIVE / "src/lib.rs",
        code.replace(old, "use light::{Family, v2::{Estimator, Mode}};").encode(),
    )
    for flags in (
        ["--release"],
        ["--profile", "wasm", "--target", "wasm32-unknown-unknown"],
    ):
        env = dict(os.environ, CARGO_TARGET_DIR=str(NATIVE / "target"))
        if "--target" in flags:
            env["RUSTFLAGS"] = "-C link-arg=--export=__heap_base"
        subprocess.run(
            ["cargo", "build", "--offline", *flags], cwd=NATIVE, env=env, check=True
        )

    sys.path.insert(0, str(ROOT / "scripts"))
    import package

    package.TARGET = NATIVE / "target"
    py = DIR / "tocolo_light"
    put(
        py / "__init__.py",
        (ROOT / "bindings/python/tocolo_light/__init__.py").read_bytes(),
    )
    put(py / package.LIB, (package.TARGET / "release" / package.LIB).read_bytes())
    put(py / "_accelerator.abi3.so", package.accelerator())
    put(
        DIR / "core.wasm",
        (package.TARGET / "wasm32-unknown-unknown/wasm/tocolo_light.wasm").read_bytes(),
    )
    source = ROOT / "bindings/js"
    put(
        DIR / "engine.mjs",
        (source / "node.js").read_bytes()
        + (source / "engine.js").read_bytes()
        + b"\nexport { Estimator };\n",
    )
    # Slice row zero, including each special-case table, for the language ports.
    data = (ROOT / ASSETS[0]).read_bytes()
    raw = next((package.TARGET / "release/build").glob("**/out/rates.bin")).read_bytes()
    families = len(data) // (1 << 18)
    assert families == 26
    block = 1 << 17
    unigrams = (ROOT / ASSETS[2]).read_bytes()
    put(
        DIR / "o200k.bin",
        data[:block]
        + data[families * block : (families + 1) * block]
        + raw[316 * 2 : (316 + 128) * 2]
        + unigrams[: len(unigrams) // families],
    )
    for runtime, cmd in [
        ("python", [sys.executable, ROOT / "lab/adapter_python.py"]),
        ("node", [shutil.which("node"), ROOT / "lab/adapter_node.mjs"]),
    ]:
        script = DIR / runtime
        put(
            script,
            ("#!/bin/sh\nexec " + shlex.join(list(map(str, cmd))) + ' "$@"\n').encode(),
        )
        script.chmod(0o755)


def fingerprint():
    return {
        name: digest(DIR / name)
        for name in (
            "engine.mjs",
            "core.wasm",
            "o200k.bin",
            "tocolo_light/__init__.py",
            "tocolo_light/libtocolo_light.dylib",
            "tocolo_light/_accelerator.abi3.so",
        )
    }


def verify():
    docs = [
        "",
        "1",
        "※",
        "z",
        "10",
        "++",
        "🚀",
        "a\u0000b",
        "Hola, 世界!",
        "é" * 2048,
        "123456" * 600,
        " " * 5000,
    ]
    for n in (
        3,
        4,
        7,
        9,
        29,
        65,
        127,
        255,
        511,
        512,
        513,
        2047,
        2048,
        2049,
        2050,
        8193,
        131073,
    ):
        docs.extend([("abcd! 91-" * n)[:n], "🐍" * n, "0" * n])
    put(DIR / "check.json", json.dumps(docs, ensure_ascii=False).encode())
    for runtime in OPS:
        from energy import worker

        with worker(str(DIR / runtime), [DIR / "check.json"], CURRENT) as (
            _,
            size,
            send,
        ):
            assert size == len(docs) and send("verify", 0)


def measure():
    sample = meter()
    manifest = fingerprint()
    for index in range(PROCESSES):
        for name in ("panel", "128000"):
            for runtime in list(OPS)[:: (-1 if index % 2 else 1)]:
                measurements = observe(
                    name,
                    str(DIR / runtime),
                    index,
                    sample,
                    ROUNDS,
                    MILLIS,
                    paths(name),
                    OPS[runtime],
                    CURRENT,
                )
                measurements["tables"] = manifest
                put(
                    DIR / f"{name}-{runtime}-{index}.json",
                    json.dumps(measurements).encode(),
                )
    assert manifest == fingerprint()


def report(check):
    out = {
        "reference": BASE,
        "python": platform.python_version(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_ms": MILLIS,
        "groups": {},
    }
    # Native build IDs need only be identical within a run.
    fingerprint = None
    for name in ("panel", "128000"):
        keys = {file.name: digest(file) for file in paths(name)}
        baseline = [json.loads(path(name, 0, i).read_bytes()) for i in range(PROCESSES)]
        counts = baseline[0]["counts"]
        groups = [json.loads(f.read_bytes()) for f in paths(name)]
        texts = [s for group in groups for s in group]
        units = [(len(t.encode("utf-16-le")) + 7) // 8 for t in texts]
        tokens = sum(counts["regular"])
        group = {
            "documents": len(texts),
            "bytes": sum(len(s.encode()) for s in texts),
            "inputs": keys,
        }
        terms = {k: counts[k] for k in ("fast", "balanced", "bytes4", "chars4")}
        terms["units4"] = units
        sections = {"all": slice(None)}
        if name == "panel":
            offset = 0
            for part, rows in zip(NAMES, groups, strict=True):
                sections[part] = slice(offset, offset + len(rows))
                offset += len(rows)
        group["accuracy"] = {
            part: {
                op: errors(counts["regular"][section], values[section])
                for op, values in terms.items()
            }
            for part, section in sections.items()
        }
        group["rust"] = {
            k: timing(baseline, k, len(texts), tokens)
            for k in ("fast", "balanced", "bytes4", "chars4", "regular", "sampled")
        }
        for runtime, ops in OPS.items():
            runs = []
            for i in range(PROCESSES):
                run = json.loads((DIR / f"{name}-{runtime}-{i}.json").read_bytes())
                if fingerprint is None:
                    fingerprint = run["tables"]
                validate(run, name, CURRENT, i, keys, fingerprint, ops)
                for op, data in run["counts"].items():
                    if op == "units4":
                        want = units
                    elif op in ("chars4", "decode_length"):
                        want = counts["chars4"]
                    elif op in ("bytes4", "encode_length"):
                        want = counts["bytes4"]
                    elif op == "balanced":
                        want = counts["balanced"]
                    else:
                        want = counts["fast"]
                    assert data == want, (name, runtime, op)
                runs.append(run)
            group[runtime] = {op: timing(runs, op, len(texts), tokens) for op in ops}
        out["groups"][name] = group
    out["artifacts"] = fingerprint
    export(REPORT, out, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("build", "test", "measure", "report")
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Enable validation checks")
    for action in args.actions:
        if action == "build":
            build()
        elif action == "test":
            verify()
        elif action == "measure":
            measure()
        else:
            report(args.check)
