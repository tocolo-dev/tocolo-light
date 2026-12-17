"""Freeze progressively wider lookups and compare equivalent memory layouts."""

import argparse
import json
import subprocess

import machine_preview
import policy_benchmark as policy
import projection_benchmark as projection
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "suffix-native"
DIR = OUT / "suffix"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
VALIDATE = projection.GROUPS
GROUPS = policy.GROUPS
JOBS = projection.JOBS + tuple((g, i) for g in GROUPS for i in EXACT)
OPS = (
    "direct4",
    "suffix2",
    "suffix3",
    "suffix4",
    "adjacent2",
    "adjacent3",
    "adjacent4",
    "packed2",
    "packed3",
    "packed4",
    "switch3",
    "switch4",
    "next_fast",
    "next_balanced",
)


def paths(group):
    return policy.paths(group) if group in GROUPS else projection.paths(group)


def operations(group):
    return ("bytes4", "chars4", *OPS) if group in GROUPS else OPS


def families(group):
    return EXACT if group in GROUPS else REPRESENTATIVE


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(group):
    ops = (*operations(group), "regular")
    return (*ops, "sampled") if group in GROUPS else ops


def weights(i):
    name = PROFILES[i][0]
    stems = (
        "machine-corrected",
        "machine-delta",
        "quick-direct",
        "suffix-2",
        "suffix-3",
        "suffix-4",
    )
    return {k: digest(OUT / f"{k}-{name}.bin") for k in stems}


def build():
    core = machine_preview.assemble(NATIVE)
    v2 = core / "src/v2"
    put(v2 / "suffix.rs", (ROOT / "lab/suffix.rs").read_bytes())
    mod = v2 / "mod.rs"
    put(mod, mod.read_bytes() + b"\nmod suffix;\n")
    # Reuse Direct's endpoints, sampling, run detection and quantization.
    # P=1 uses the original byte read. Wider rows hold related scores together.
    target = v2 / "boundary.rs"
    code = target.read_text()
    entry = "let entry = &self.rates[index as usize & (B - 1)];"
    for old, new in (
        ("const P: usize = 2>", "const P: usize = 2, const PACKED: bool = false>"),
        (
            "const P: usize> Boundary<'a, N, K, B, P> {",
            "const P: usize, const PACKED: bool> Boundary<'a, N, K, B, P, PACKED> {",
        ),
        (
            "assert!(B == PAIRS || B == 1 << 24);\n            assert!(matches!(P, 1 | 2));",
            """if P > 2 {
                assert!(matches!(P, 4 | 8 | 16) && B == 1 << 24 && N == 0);
            } else {
                assert!(!PACKED && matches!(P, 1 | 2));
                assert!(B == PAIRS || B == 1 << 24 ||
                        (N == 0 && P == 1 && (B == 1 << 26 || B == 1 << 27 || B == 1 << 28)));
            }""",
        ),
        (
            entry,
            entry
            + """
        if P > 2 {
            return (i64::from(super::suffix::read::<P, PACKED>(entry, index)) - 64) * 64;
        }""",
        ),
    ):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    put(target, code.encode())
    return native(True, folder=NATIVE, light=core, source="suffix_bench.rs")


def snapshot():
    pilot = projection.check_frozen()
    held = policy.check_frozen()
    tables = {PROFILES[i][0]: weights(i) for i in EXACT}
    for name, hashes in tables.items():
        old = held["parameters"][name]
        assert hashes["quick-direct"] == old["quick-direct"]
        assert hashes["machine-corrected"] == old["corrected.bin"]
        assert hashes["machine-delta"] == old["extra.bin"]
        if name in pilot["parameters"]:
            assert hashes["suffix-2"] == pilot["parameters"][name]["view-low02"]
    source = (
        "suffix_benchmark.py",
        "suffix_report.py",
        "suffix_fit.py",
        "suffix.rs",
        "suffix_bench.rs",
        "latency.rs",
        "projection_fit.py",
        "projection_report.py",
        "policy_report.py",
        "boundary.rs",
        "boundary_fit.py",
        "language_fit.py",
        "machine_fit.py",
        "delta_fit.py",
        "machine_preview.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "controls": {s.DIR.name: digest(s.FROZEN) for s in (policy, projection)},
        "parameters": tables,
        "sources": {k: digest(ROOT / "lab" / k) for k in source},
        "inputs": {
            g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": held["independent"],
        "ops": {g: list(operations(g)) for g in (*VALIDATE, *GROUPS)},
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
        subprocess.run(
            [
                "cargo",
                "test",
                "--offline",
                "--locked",
                "--release",
                "--features",
                "parallel",
                "--bin",
                "v2-benchmark",
            ],
            cwd=NATIVE,
            check=True,
        )
        return
    if stage == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    saved = check_frozen()
    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:

        def key(i):
            return saved["parameters"][PROFILES[i][0]]

        for g in VALIDATE if stage == "validation" else GROUPS:
            capture(EXE, g, paths(g), operations(g), key, DIR, families(g), light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("test", "freeze", "validation", "score", "measure")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.tasks:
        run(stage, args.check, args.resume)
