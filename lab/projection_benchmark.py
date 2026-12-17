"""Audit single-read alternatives with two neighbors on existing validation sets."""

import argparse
import json

import machine_preview
import quad_benchmark as quad
from arch_checks import test_native
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "projection-native"
DIR = OUT / "projection"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
VIEWS = ("low22", "low33", "high22", "low02", "high02")
OPS = ("direct4", *VIEWS, "next_fast", "next_balanced")
GROUPS = quad.GROUPS
JOBS = tuple(
    (g, i)
    for g in ("field", "syntax", "confirm", "transfer", "documents")
    for i in REPRESENTATIVE
)
paths = quad.paths


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    assert group in GROUPS
    return (*OPS, "regular")


def weights(i):
    name = PROFILES[i][0]
    stems = (
        "machine-corrected",
        "machine-delta",
        "quick-direct",
        *("view-" + k for k in VIEWS),
    )
    return {k: digest(OUT / f"{k}-{name}.bin") for k in stems}


def build():
    core = machine_preview.assemble(NATIVE)
    v2 = core / "src/v2"
    put(v2 / "projection.rs", (ROOT / "lab/projection.rs").read_bytes())
    mod = v2 / "mod.rs"
    put(mod, mod.read_bytes() + b"\nmod projection;\n")
    # Add a compile-time choice of address to the isolated copy of
    # Direct. No changes to score arithmetic, guards, sampling or edges.
    target = v2 / "boundary.rs"
    code = target.read_text()
    for old, new in (
        ("const P: usize = 2>", "const P: usize = 2, const VIEW: u8 = 0>"),
        (
            "const P: usize> Boundary<'a, N, K, B, P> {",
            "const P: usize, const VIEW: u8> Boundary<'a, N, K, B, P, VIEW> {",
        ),
        (
            "assert!(B == PAIRS || B == 1 << 24);",
            """assert!(match VIEW {
                0 => B == PAIRS || B == 1 << 24,
                1..=3 => B == 1 << 24 && N == 0 && P == 1,
                4 | 5 => B == 1 << 26 && N == 0 && P == 1,
                _ => false,
            });""",
        ),
        (
            "let entry = &self.rates[index as usize",
            "let entry = &self.rates[super::projection::index::<VIEW>(index) as usize",
        ),
    ):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    put(target, code.encode())
    return native(True, folder=NATIVE, light=core, source="projection_bench.rs")


def snapshot():
    previous = quad.check_frozen()
    tables = {PROFILES[i][0]: weights(i) for i in REPRESENTATIVE}
    for name, hashes in tables.items():
        for k in ("quick-direct", "machine-corrected", "machine-delta"):
            assert hashes[k] == previous["parameters"][name][k]
    source = (
        "projection_benchmark.py",
        "projection_report.py",
        "projection_fit.py",
        "projection.rs",
        "projection_bench.rs",
        "machine_fit.py",
        "delta_fit.py",
        "language_fit.py",
        "v2_fit.py",
        "boundary.rs",
        "machine_preview.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "controls": digest(quad.FROZEN),
        "parameters": tables,
        "sources": {k: digest(ROOT / "lab" / k) for k in source},
        "data": previous["data"],
        "ops": list(OPS),
        "executable": digest(EXE),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


def run(stage, check, resume):
    if stage == "test":
        build()
        test_native(NATIVE)
    elif stage == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
    elif stage == "score":
        saved = check_frozen()

        def key(i):
            return saved["parameters"][PROFILES[i][0]]

        for g in GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, REPRESENTATIVE, light)
        check_frozen()
    else:
        check_frozen()
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
        check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "freeze", "score", "measure"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.tasks:
        run(stage, args.check, args.resume)
