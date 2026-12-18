"""Compare coarse and detailed samples at the same positions on validation data."""

import argparse
import json
import subprocess

import machine_preview
import policy_benchmark as previous
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from density_fit import DIR, MODES, PARAMETERS, table
from energy import digest, put
from language_benchmark import capture
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "density-native"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
GROUPS = (*previous.GROUPS, *previous.VALIDATE)
CONTROLS = ("bytes4", "chars4", "direct4", "next_fast", "next_balanced")
SAMPLES = ("narrow512", "narrow1024", "narrow2048")
VECTOR = (
    "coarse",
    "scalar512",
    "vector512",
    "vector512x8",
    "vector1024",
    "vector2048",
    "paired512",
    "paired512x8",
    "paired1024",
    "high512",
    "high1024",
)
OPS = (*CONTROLS, *SAMPLES, *VECTOR)
JOBS = tuple(
    (g, i)
    for g in ("everyday", "longform", "documents", "transfer", "practical")
    for i in REPRESENTATIVE
)
paths = previous.paths


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    assert group in GROUPS
    return (*OPS, "regular")


def weights(i):
    params = previous.weights(i)
    return {k: params[k] for k in ("corrected.bin", "extra.bin", "quick-direct")} | {
        mode: digest(table(i, mode)) for mode in MODES
    }


def build():
    core = machine_preview.assemble(NATIVE)
    parent = core / "src/v2/boundary.rs"
    assert "numbers::candidate" in parent.read_text()
    put(parent, parent.read_bytes() + b"\npub mod density;\n")
    put(core / "src/v2/boundary/density.rs", (ROOT / "lab/density.rs").read_bytes())
    base = previous.NATIVE
    manifest = (base / "Cargo.toml").read_text()
    for old, new in (
        (str(base / "light"), str(core)),
        ("policy_bench.rs", "density_bench.rs"),
        (
            "[dependencies]",
            '[dependencies]\nfearless_simd = { version = "=1.3.0", features = ["force_support_fallback"] }',
        ),
    ):
        assert manifest.count(old) == 1
        manifest = manifest.replace(old, new)
    # Retain the earlier pins and enable the same parallel reference features.
    put(NATIVE / "Cargo.toml", manifest.encode())
    put(NATIVE / "Cargo.lock", (base / "Cargo.lock").read_bytes())
    for cmd in ("build", "test"):
        subprocess.run(
            [
                "cargo",
                cmd,
                "--offline",
                "--release",
                "--features",
                "parallel",
                "--bin",
                "v2-benchmark",
            ],
            cwd=NATIVE,
            check=True,
        )
    test_native(NATIVE)


def snapshot():
    orig = previous.check_frozen()
    params = json.loads(PARAMETERS.read_bytes())
    assert params["controls"] == digest(previous.FROZEN)
    assert params["source"] == digest(ROOT / "lab/density_fit.py")
    tables = {}
    for i in EXACT:
        name = PROFILES[i][0]
        data = weights(i)
        for k in MODES:
            assert data[k] == params["parameters"][k][name]
        assert all(
            orig["parameters"][name][k] == data[k] for k in data if k not in MODES
        )
        tables[name] = data
    files = (
        "density.rs",
        "density_simd.rs",
        "density_bench.rs",
        "density_fit.py",
        "density_benchmark.py",
        "density_report.py",
        "density_audit.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "prior": digest(previous.FROZEN),
        "parameters": tables,
        "fit": digest(PARAMETERS),
        "inputs": orig["inputs"],
        "operations": list(OPS),
        "sources": {k: digest(ROOT / "lab" / k) for k in files},
        "lock": digest(NATIVE / "Cargo.lock"),
        "executable": digest(EXE),
    }


def check_frozen():
    out = json.loads(FROZEN.read_bytes())
    assert out == snapshot()
    return out


def run(task, check, resume):
    if task == "build":
        build()
    elif task == "freeze":
        export(FROZEN, snapshot(), check)
    elif task == "measure":
        check_frozen()
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
        check_frozen()
    else:
        snap = check_frozen()

        def key(i):
            return snap["parameters"][PROFILES[i][0]]

        for g in GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, EXACT, light)
        check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("build", "freeze", "score", "measure")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    for step in args.tasks:
        run(step, args.check, args.resume)
