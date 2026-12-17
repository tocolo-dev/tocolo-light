"""Compare low-cost scans using the same calibration and the same digit policy."""

import argparse
import json

import confirm_benchmark as previous
import document_benchmark as docs
import lean_benchmark
import numerals
import preview
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "quad-native"
EXE = NATIVE / "target/release/v2-benchmark"
DIR = OUT / "quad"
FROZEN = DIR / "frozen.json"
TABLES = (
    "quick-stride",
    "quick-direct",
    "quick-patch",
    "quick-flank",
    "quick-quad",
    "world-stride",
    "command-direct",
    "four-patch",
)
METHODS = (
    "bytes4",
    "chars4",
    "stride",
    "patch",
    "flank",
    "quad2",
    "quad4",
    "direct2",
    "direct4",
    "through128",
    "next_fast",
    "blocks",
    "next_balanced",
)
OPS = (*METHODS, "old_stride", "old_direct", "old_patch")
GROUPS = (
    "field",
    "confirm",
    "syntax",
    "practical",
    "transfer",
    "challenge",
    "structured15",
    "numbers",
    "documents",
)
JOBS = tuple(("field", i) for i in EXACT) + tuple(
    (g, i)
    for g in ("confirm", "syntax", "practical", "transfer", "documents")
    for i in REPRESENTATIVE
)


def paths(group):
    return (docs if group == "documents" else previous).paths(group)


def timed(group):
    if group in ("field", "documents"):
        return (*METHODS, "regular")
    return (*METHODS[2:], "regular")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def weights(i):
    old = previous.weights(i)
    h = {k: old[k] for k in ("machine-corrected", "machine-delta", "machine-block")}
    family = PROFILES[i][0]
    h.update({k: digest(OUT / f"{k}-{family}.bin") for k in TABLES})
    return h


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    numerals.install(core)
    root = core / "src/v2"
    mod = root / "mod.rs"
    for k in ("four", "stride", "block", "quad"):
        code = (ROOT / f"lab/{k}.rs").read_text()
        if k == "block":
            code = lean_benchmark.choices(code)
            put(root / "block/select.rs", (ROOT / "lab/select.rs").read_bytes())
        if k != "quad":
            assert code.count("Run::candidate(b)") == 1
            code = code.replace(
                "Run::candidate(b)", "super::numbers::candidate(b, family)"
            )
            code = code.replace("Mode, Run, offset", "Mode, offset")
        put(root / f"{k}.rs", code.encode())
        put(mod, mod.read_bytes() + f"\npub mod {k};\n".encode())
    return native(True, folder=NATIVE, light=core, source="quad_bench.rs")


def snapshot():
    base = docs.check_frozen()
    files = (
        "quad_bench.rs",
        "quad.rs",
        "quad_benchmark.py",
        "quad_fit.py",
        "arch_checks.py",
        "quad_report.py",
        "four_fit.py",
        "four.rs",
        "six_fit.py",
        "stride.rs",
        "stride_fit.py",
        "boundary_fit.py",
    )
    return {
        "reference": BASE,
        "control": [base["executable"], base["previous"]],
        "previous_parameters": base["previous_parameters"],
        "data": {g: {f.name: digest(f) for f in paths(g)} for g in GROUPS},
        "sources": {k: digest(ROOT / "lab" / k) for k in files},
        "previous_sources": base["previous_sources"],
        "parameters": {PROFILES[i][0]: weights(i) for i in EXACT},
        "operations": list(OPS),
        "executable": digest(EXE),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert snapshot() == saved
    return saved


def run(task, resume, check):
    if task == "test":
        build()
        test_native(NATIVE)
        return
    if task == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    info = check_frozen()
    if task == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:

        def key(i):
            return info["parameters"][PROFILES[i][0]]

        for g in GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, EXACT, light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "freeze", "score", "measure"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        run(task, args.resume, args.check)
