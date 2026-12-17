"""Use only previously frozen parameters to combine scripts, costs and samplers."""

import argparse
import json
import subprocess

import han_benchmark as han
import lean_benchmark
import machine_preview
import multirate_benchmark as multi
import quad_benchmark as quad
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture, check_inputs
from policy_references import DIR, GROUPS, SOURCE, pinned
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "policy-native"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
VALIDATE = (
    "field",
    "confirm",
    "syntax",
    "practical",
    "transfer",
    "challenge",
    "documents",
    "reading",
)
JOBS = tuple((g, i) for g in GROUPS for i in EXACT) + tuple(
    (g, i) for g in ("field", "syntax", "reading") for i in REPRESENTATIVE
)
METHODS = (
    "bytes4",
    "chars4",
    "direct4",
    "through128",
    "next_fast",
    "blocks",
    "next_balanced",
    "sparse",
    "policy_fast",
    "dense",
    "policy_shared",
    "policy_detailed",
    "selective",
)
SAME = ("fast_cached", "fast_grouped", "detailed_grouped")
OPS = (*METHODS, *SAME, "route_fast", "route_balanced", "han2", "han4")


def paths(group):
    if group in GROUPS:
        return [DIR / (group + ".json")]
    return han.paths(group)


def timed(group):
    return (
        (*METHODS, *SAME, "regular", "sampled")
        if group in GROUPS
        else (*METHODS[2:], *SAME, "regular")
    )


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def weights(i):
    family = PROFILES[i][0]
    return {
        **han.tables(i),
        **{
            key: digest(OUT / f"{key}-{family}.bin")
            for key in ("machine-block", "quick-direct")
        },
    }


def build():
    core = machine_preview.assemble(NATIVE)
    v2 = core / "src/v2"
    lab = ROOT / "lab"
    for name in ("policy", "han"):
        put(v2 / (name + ".rs"), (lab / (name + ".rs")).read_bytes())
    put(v2 / "han/scan.rs", (lab / "han_scan.rs").read_bytes())
    source = lean_benchmark.choices((lab / "block.rs").read_text())
    assert source.count("Run::candidate(b)") == 1
    source = source.replace(
        "Run::candidate(b)", "super::numbers::candidate(b, family)"
    ).replace("Mode, Run, offset", "Mode, offset")
    put(v2 / "block.rs", source.encode())
    put(v2 / "block/select.rs", (lab / "select.rs").read_bytes())
    put(v2 / "fold/multirate.rs", (lab / "multirate.rs").read_bytes())
    for path, addition in (
        ("han.rs", b"pub mod scan;"),
        ("fold.rs", b"mod multirate;"),
        ("mod.rs", b"pub mod block;\npub mod han;\npub mod policy;"),
    ):
        file = v2 / path
        put(file, file.read_bytes() + b"\n" + addition + b"\n")
    return native(True, folder=NATIVE, light=core, source="policy_bench.rs")


def snapshot():
    check_inputs(SOURCE, pinned())
    earlier = han.check_frozen(), quad.check_frozen(), multi.check_frozen()
    tables = {PROFILES[i][0]: weights(i) for i in EXACT}
    for name, values in tables.items():
        h, q, m = [p["parameters"][name] for p in earlier]
        assert all(values[k] == v for k, v in h.items())
        assert all(values[k] == v for k, v in m.items())
        for k in ("machine-block", "quick-direct"):
            assert q[k] == values[k]
        assert q["machine-corrected"] == values["corrected.bin"]
        assert q["machine-delta"] == values["extra.bin"]
    files = (
        "policy.rs",
        "policy_bench.rs",
        "workload.rs",
        "policy_inputs.py",
        "policy_references.py",
        "policy_benchmark.py",
        "policy_report.py",
        "length_bound.py",
        "practical_report.py",
        "han_report.py",
        "multirate_report.py",
        "quad_report.py",
        "lean_benchmark.py",
        "machine_preview.py",
        "arch_checks.py",
        "han.rs",
        "han_scan.rs",
        "block.rs",
        "multirate.rs",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "input_manifest": pinned(),
        "inputs": {
            g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": digest(DIR / "counts.json"),
        "parameters": tables,
        "sources": {k: digest(ROOT / "lab" / k) for k in files},
        "controls": {s.DIR.name: digest(s.FROZEN) for s in (han, quad, multi)},
        "operations": list(OPS),
        "executable": digest(EXE),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert snapshot() == saved
    return saved


def run(task, check, resume):
    if task == "test":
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
    if task == "freeze":
        if not check:
            build()
        export(FROZEN, snapshot(), check)
        return
    snap = check_frozen()
    if task == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:

        def manifest(i):
            return snap["parameters"][PROFILES[i][0]]

        for g in VALIDATE if task == "validation" else GROUPS:
            capture(EXE, g, paths(g), OPS, manifest, DIR, EXACT, light)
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
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for stage in args.tasks:
        run(stage, args.check, args.resume)
