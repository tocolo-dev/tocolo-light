"""Verify prior panels and freeze the selected methods before the field test."""

import argparse
import json
import platform
import subprocess

import app_peers
import bridge_benchmark as bridge
import preview
import query_benchmark as old
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export, validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, private_crate, put
from field_references import DIR, PINNED, SOURCE
from language_benchmark import capture, check_inputs
from panel_references import CURRENT
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import light, record

NATIVE = OUT / "field-native"
FROZEN = DIR / "frozen.json"
GROUP = "field"
VALIDATE = (old.GROUP, *old.VALIDATE)
JOBS = tuple((GROUP, i) for i in EXACT)
OPS = (
    "bytes4",
    "chars4",
    "v2fast",
    "v2balanced",
    "stride",
    "direct",
    "fast",
    "balanced",
    "new_fast",
    "full_pair",
    "new_balanced",
    "behind",
    "block_plain",
    "limit96",
    "limit128",
)
BRIDGES = {
    "python": ("chars4", "bytes4", "fast", "balanced", "fast_bytes", "balanced_bytes"),
    "node": (
        "units4",
        "bytes4",
        "fast",
        "balanced",
        "fast_bytes",
        "balanced_bytes",
        "resident_fast",
        "resident_balanced",
    ),
}


def paths(group):
    return [DIR / "inputs.json"] if group == GROUP else old.paths(group)


def profiles(group):
    return EXACT if group == GROUP else old.profiles(group)


def weights(i):
    previous = preview.verify(i)
    revised = preview.verify(i, revised=True)
    family = PROFILES[i][0]
    return {
        "command-corrected": previous["corrected.bin"],
        "six-delta": previous["extra.bin"],
        "technical-corrected": revised["corrected.bin"],
        "technical-delta": revised["extra.bin"],
        **{
            k: digest(OUT / f"{k}-{family}.bin")
            for k in ("command-direct", "world-stride", "stencil-behind", "block-plain")
        },
    }


def timed(group):
    assert group == GROUP
    return (*OPS, "regular", "sampled")


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def build():
    core = private_crate(
        NATIVE,
        boundary=True,
        stride=True,
        modules=("six", "fold", "stencil", "block"),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )
    return native(True, folder=NATIVE, light=core, source="field_bench.rs")


def test():
    for cmd in (
        ["test", "--release", "-p", "tocolo-light", "--lib"],
        [
            "clippy",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
            "--",
            "-D",
            "warnings",
        ],
        [
            "clippy",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--tests",
            "--",
            "-D",
            "warnings",
        ],
    ):
        subprocess.run(["cargo", cmd[0], "--offline", *cmd[1:]], cwd=NATIVE, check=True)


def bridge_file(runtime, index):
    return DIR / f"bridge-{runtime}-{index}.json"


def measure_bridges(resume):
    info = bridge.fingerprint(revised=True)
    versions = {
        "python": platform.python_version(),
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
    }
    inputs = paths(GROUP)
    files = {p.name: digest(p) for p in inputs}
    sample = meter()
    for j in range(PROCESSES):
        for runtime in list(BRIDGES)[:: (-1 if j % 2 else 1)]:
            path = bridge_file(runtime, j)
            ops = BRIDGES[runtime]
            if resume and path.is_file():
                saved = json.loads(path.read_bytes())
                validate(saved, GROUP, CURRENT, j, files, info, ops)
                assert saved["version"] == versions[runtime]
                continue
            result = observe(
                GROUP,
                str(bridge.REVISED / runtime),
                j,
                sample,
                ROUNDS,
                MILLIS,
                inputs,
                ops,
                CURRENT,
            )
            result["tables"] = info
            result["version"] = versions[runtime]
            put(path, json.dumps(result).encode())
    assert info == bridge.fingerprint(revised=True)


def snapshot():
    check_inputs(SOURCE, PINNED)
    sources = (
        "block.rs",
        "boundary.rs",
        "fold.rs",
        "metered.rs",
        "preview.rs",
        "revised.rs",
        "six.rs",
        "stencil.rs",
        "stream.rs",
        "stride.rs",
        "field_bench.rs",
        "field_benchmark.py",
        "field_inputs.py",
        "field_references.py",
        "field_report.py",
        "bridge_benchmark.py",
        "family_timing.py",
        "app_peers.py",
        "preview.py",
        "practical_report.py",
        "query_report.py",
        "four_report.py",
        "technical_inputs.py",
        "technical_fit.py",
        "block_fit.py",
        "stencil_fit.py",
    )
    return {
        "reference": BASE,
        "data": PINNED,
        "inputs": digest(paths(GROUP)[0]),
        "checks": digest(DIR / "counts.json"),
        "methods": list(OPS),
        "files": {name: digest(ROOT / "lab" / name) for name in sources},
        "executable": digest(NATIVE / "target/release/v2-benchmark"),
        "parameters": {PROFILES[i][0]: weights(i) for i in EXACT},
        "bridge": bridge.fingerprint(revised=True),
        "peers": app_peers.fingerprints(),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


def run(task, resume):
    if task == "test":
        build()
        test()
        return
    if task == "adapters":
        bridge.build(revised=True)
        bridge.test(revised=True)
        return
    if task == "freeze":
        build()
        export(FROZEN, snapshot(), False)
        return
    check_frozen()
    exe = NATIVE / "target/release/v2-benchmark"
    if task == "measure":
        record(exe, JOBS, resume, weights, runfile, paths, timed)
    elif task == "peers":
        app_peers.measure(GROUP, DIR, paths)
    elif task == "bridge":
        measure_bridges(resume)
    else:
        for g in VALIDATE if task == "validation" else (GROUP,):
            capture(exe, g, paths(g), OPS, weights, DIR, profiles(g), light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=(
            "test",
            "adapters",
            "freeze",
            "validation",
            "score",
            "measure",
            "peers",
            "bridge",
        ),
    )
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        run(task, args.resume)
