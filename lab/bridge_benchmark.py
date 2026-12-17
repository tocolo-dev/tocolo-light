"""Check end-to-end private preview adapters using the existing C and Wasm boundary."""

import argparse
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys

import preview
import transfer_benchmark as reference
from boundary_labels import OUT
from boundary_report import export, validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, put, worker
from energy_report import errors, timing
from panel_references import CURRENT
from profiles import BASE, ROOT

DIR = OUT / "bridge"
REVISED = OUT / "revised-bridge"
REPORT = ROOT / "docs/bridge.json"
GROUPS = ("transfer", "challenge", "8192", "128000")
BOTH = ("fast", "balanced", "fast_bytes", "balanced_bytes", "details_fast", "bytes4")
OPS = {
    "python": (*BOTH, "chars4", "ctypes_fast", "decode_fast", "decode_length"),
    "node": (*BOTH, "units4", "resident_fast", "resident_balanced"),
}
KIT = "tocolo_light_preview"


def replace(text, changes):
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Unexpected source for {before}")
        text = text.replace(before, after)
    return text


def rust(src):
    # Keep buffer handling, input validation and the existing status contract
    # intact. Only the private copy advertises a single family and two modes.
    return replace(
        src,
        (
            (
                "use light::{Estimator, Family, Mode};",
                """extern crate light as tocolo_light;
pub mod preview;
use preview::{Estimator, Mode};
use light::Family;""",
            ),
            (".get(id as usize)", ".get(id as usize).filter(|_| id == 0)"),
            (
                "Family::resolve(id).map_or(BAD_FAMILY, |family| i32::from(family.index()))",
                """match Family::resolve(id) {
        Ok(f) if f.index() == 0 => 0,
        _ => BAD_FAMILY,
    }""",
            ),
            (
                ".and_then(Family::from_index)",
                ".and_then(Family::from_index).filter(|f| f.index() == 0)",
            ),
            ("        2 => Mode::Full,\n        3 => Mode::Tiny,\n", ""),
            (
                "Estimator::from_family(family)\n        .with_mode(mode)\n        .estimate(text)",
                """Estimator::calibrated(family,
        include_bytes!("corrected.bin"), include_bytes!("extra.bin")).estimate(text, mode)""",
            ),
        ),
    )


def python_adapter(src):
    return replace(
        src,
        (
            ('__version__ = "0.1.0"', '__version__ = "0.0.0"'),
            (
                'Literal["balanced", "fast", "full", "tiny"]',
                'Literal["balanced", "fast"]',
            ),
            ('("balanced", "fast", "full", "tiny")', '("balanced", "fast")'),
            ("balanced, fast, full or tiny", "balanced or fast"),
            (
                '    method: Literal["tocolo-light-v1"] = "tocolo-light-v1"',
                """
    @property
    def method(self):
        return "light-preview-corrected" if self.mode == "fast" else "light-preview-six"
""",
            ),
        ),
    )


def javascript_adapter(src):
    return (
        replace(
            src,
            (
                ('["balanced", "fast", "full", "tiny"]', '["balanced", "fast"]'),
                ("balanced, fast, full or tiny", "balanced or fast"),
                (
                    'method: "tocolo-light-v1"',
                    'method: this.#mode === 0 ? "light-preview-six" : "light-preview-corrected"',
                ),
            ),
        )
        + "\nexport { Estimator, estimate, families };\n"
    )


def excerpt(text, revised):
    return text.replace("light-preview-", "light-revised-") if revised else text


def build(*, revised=False):
    source = ROOT / "bindings/native"
    folder = REVISED if revised else DIR
    native = folder / "bindings/native"
    preview.verify(0, revised=revised)
    lib = preview.core(native, revised=revised)
    manifest = replace(
        (source / "Cargo.toml").read_text(),
        [('path = "../.."', f"path = {json.dumps(str(lib))}")],
    )
    release = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    put(
        native / "Cargo.toml",
        (manifest + "\n[workspace]\n[profile.release]" + release).encode(),
    )
    put(native / "build.rs", (source / "build.rs").read_bytes())
    src = rust((source / "src/lib.rs").read_text())
    if revised:
        src = replace(
            src, [("pub mod preview;", '#[path = "revised.rs"]\npub mod preview;')]
        )
        put(native / "src/revised.rs", (ROOT / "lab/revised.rs").read_bytes())
    put(native / "src/lib.rs", src.encode())
    put(native / "src/preview.rs", (ROOT / "lab/preview.rs").read_bytes())
    for name, path in preview.filenames(0, revised=revised).items():
        put(native / "src" / name, path.read_bytes())
    for args in (
        ["--release"],
        ["--profile", "wasm", "--target", "wasm32-unknown-unknown"],
    ):
        env = dict(os.environ, CARGO_TARGET_DIR=str(native / "target"))
        if "--target" in args:
            env["RUSTFLAGS"] = "-C link-arg=--export=__heap_base"
        subprocess.run(
            ["cargo", "build", "--offline", *args], cwd=native, check=True, env=env
        )

    sys.path.insert(0, str(ROOT / "scripts"))
    import package

    package.TARGET = native / "target"
    py = ROOT / "bindings/python/tocolo_light/__init__.py"
    put(
        folder / KIT / "__init__.py",
        excerpt(python_adapter(py.read_text()), revised).encode(),
    )
    put(
        folder / KIT / package.LIB,
        (package.TARGET / "release" / package.LIB).read_bytes(),
    )
    put(folder / KIT / "_accelerator.abi3.so", package.accelerator())
    put(
        folder / "core.wasm",
        (package.TARGET / "wasm32-unknown-unknown/wasm/tocolo_light.wasm").read_bytes(),
    )
    js = ROOT / "bindings/js"
    data = (js / "node.js").read_text() + (js / "engine.js").read_text()
    put(folder / "engine.mjs", excerpt(javascript_adapter(data), revised).encode())
    for key, args in (
        ("python", [sys.executable, ROOT / "lab/bridge_python.py"]),
        ("node", [shutil.which("node"), ROOT / "lab/bridge_node.mjs"]),
    ):
        if revised:
            # Private copies allow both workspaces to be tested together without
            # changing the original workers or their frozen source checksums.
            worker_source = args[1]
            code = excerpt(worker_source.read_text(), True)
            before, after = {
                "python": (
                    'Path(__file__).resolve().parents[1] / "target/lab/boundary/bridge"',
                    "Path(__file__).resolve().parent",
                ),
                "node": ('"../target/lab/boundary/bridge/"', '"./"'),
            }[key]
            args[1] = folder / worker_source.name
            put(args[1], replace(code, [(before, after)]).encode())
        path = folder / key
        put(
            path,
            (
                "#!/bin/sh\nexec " + shlex.join(list(map(str, args))) + ' "$@"\n'
            ).encode(),
        )
        path.chmod(0o755)


def fingerprint(*, revised=False):
    folder = REVISED if revised else DIR
    scripts = folder if revised else ROOT / "lab"
    return {
        path.name: digest(path)
        for path in (
            folder / "core.wasm",
            folder / "engine.mjs",
            folder / KIT / "__init__.py",
            folder / KIT / "_accelerator.abi3.so",
            folder / KIT / "libtocolo_light.dylib",
            scripts / "bridge_node.mjs",
            scripts / "bridge_python.py",
        )
    }


def test(*, revised=False):
    folder = REVISED if revised else DIR
    data = ["", "🦊", "h\0", "💙한글", "2" * 50, " " * 8192, "z" * 125000]
    for n in (
        1,
        2,
        7,
        19,
        63,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        32767,
        32768,
        131071,
        131072,
    ):
        data.extend([("z81!x" * n)[:n], "é" * n, ("aゼ" * n)[:n]])
    path = folder / "examples.json"
    put(path, json.dumps(data, ensure_ascii=False).encode())
    from audit_runner import predict

    expected, _ = predict(0, data, prefix="technical" if revised else None)
    for runtime in OPS:
        with worker(str(folder / runtime), [path], CURRENT) as (_, size, send):
            assert size == len(data) and send("verify", 0)
            for op in ("fast", "balanced"):
                assert tuple(send(op, 0)) == expected[op]
        print(runtime, "verified", len(data), flush=True)


def runfile(group, runtime, index):
    return DIR / f"{group}-{runtime}-{index}.json"


def measure(resume):
    sample = meter()
    manifest = fingerprint()
    for j in range(PROCESSES):
        for group in GROUPS:
            for runtime in list(OPS)[:: (-1 if j % 2 else 1)]:
                path = runfile(group, runtime, j)
                if resume and path.exists():
                    files = {p.name: digest(p) for p in reference.paths(group)}
                    validate(
                        json.loads(path.read_bytes()),
                        group,
                        CURRENT,
                        j,
                        files,
                        manifest,
                        OPS[runtime],
                    )
                    continue
                print(group, runtime, j, flush=True)
                row = observe(
                    group,
                    str(DIR / runtime),
                    j,
                    sample,
                    ROUNDS,
                    MILLIS,
                    reference.paths(group),
                    OPS[runtime],
                    CURRENT,
                )
                row["tables"] = manifest
                put(path, json.dumps(row).encode())
    assert manifest == fingerprint()


def report():
    result = {
        "reference": BASE,
        "parameters": preview.verify(0),
        "python": platform.python_version(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "processes": PROCESSES,
        "rounds": ROUNDS,
        "target_batch_ms": MILLIS,
        "groups": {},
    }
    old = json.loads((ROOT / "docs/transfer.json").read_bytes())
    manifest = fingerprint()
    for group in GROUPS:
        sources = reference.paths(group)
        files = {p.name: digest(p) for p in sources}
        texts = [s for p in sources for s in json.loads(p.read_bytes())]
        counts = json.loads(reference.runfile(group, 0, 0).read_bytes())["counts"]
        truth = counts["regular"]
        size, total = len(truth), sum(truth)
        assert len(texts) == size
        rust = old["timings"][group]["o200k"]
        assert rust["files"] == files and rust["documents"] == size
        expected = {
            "fast": counts["fast"],
            "balanced": counts["balanced"],
            "chars4": [(len(t) + 3) // 4 for t in texts],
            "bytes4": [(len(t.encode()) + 3) // 4 for t in texts],
            "units4": [(len(t.encode("utf-16-le")) + 7) // 8 for t in texts],
        }
        for k in ("fast", "balanced", "bytes4"):
            assert errors(truth, expected[k])["wape"] == rust["methods"][k]["wape"]
        data = {
            "documents": size,
            "inputs": files,
            "accuracy": {k: errors(truth, v) for k, v in expected.items()},
            "rust": {
                k: rust["methods"][k]
                for k in ("fast", "balanced", "regular", "sampled")
            },
        }
        for runtime, ops in OPS.items():
            runs = []
            for j in range(PROCESSES):
                row = json.loads(runfile(group, runtime, j).read_bytes())
                validate(row, group, CURRENT, j, files, manifest, ops)
                for op in ops:
                    name = (
                        "fast"
                        if "fast" in op
                        else "balanced"
                        if "balanced" in op
                        else "chars4"
                        if op == "decode_length"
                        else op
                    )
                    assert row["counts"][op] == expected[name], (group, runtime, op)
                runs.append(row)
            data[runtime] = {op: timing(runs, op, size, total) for op in ops}
        result["groups"][group] = data
    result["tested_files"] = manifest
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("build", "test", "measure", "report"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in args.tasks:
        if task == "report":
            export(REPORT, report(), args.check)
        elif task == "measure":
            measure(args.resume)
        else:
            {"build": build, "test": test}[task]()
