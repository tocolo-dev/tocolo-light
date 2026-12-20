"""First pass over batches, returning an ordered count for each input."""

import argparse
import os
import subprocess

import stand
from application import sweeps
from build import put, verify_export
from cache_lab import HERE, LAB, PILOT
from stand_run import STUDY

CRATE = LAB / "batch-worker"
EXE = CRATE / "target/release/climb"
ESTIMATORS = ("segmented", "compact", "plain48", "plain128")
METHODS = ("regular", "loop", *ESTIMATORS, *(k + "_par" for k in ESTIMATORS))
WIDTHS = (16, 0)  # Zero means one call on the whole panel.


def build():
    verify_export()
    manifest = (stand.CRATE / "Cargo.toml").read_text()
    manifest = manifest.replace('name="cascade"', 'name="climb"').replace(
        'path="core"', 'path="../stand-worker/core"'
    )
    put(
        CRATE / "Cargo.toml",
        manifest.replace("[dependencies]", '[dependencies]\nrayon="1"').encode(),
    )
    lock = (HERE / "Cargo.lock").read_text()
    mark = 'name = "climb"\nversion = "0.0.0"\ndependencies = [\n'
    assert lock.count(mark) == 1
    put(CRATE / "Cargo.lock", lock.replace(mark, mark + ' "rayon",\n').encode())
    protocol = (HERE / "compare.rs").read_text()
    pressure = protocol[protocol.index("fn pressure(") : protocol.index("fn burst(")]
    source = (HERE / "batch.rs").read_text().replace("// PRESSURE", pressure)
    put(CRATE / "src/main.rs", source.encode())
    for op in ("build", "clippy"):
        flags = ["--", "-D", "warnings"] if op == "clippy" else []
        subprocess.run(
            ["cargo", op, "--release", "--locked", "--offline", "-j1", *flags],
            cwd=CRATE,
            check=True,
        )


def prepare(group, profile, width):
    os.environ["LIGHT_WIDTH"] = str(width)
    data = STUDY.answers(profile, group)
    data["loop"] = data["regular"]
    data.update({k + "_par": data[k] for k in ESTIMATORS})
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "measure", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    action = p.parse_args().op
    if action == "build":
        build()
    else:
        cases = [
            {"group": g, "profile": i, "width": w}
            for g in STUDY.groups
            for i in PILOT
            for w in WIDTHS
        ]
        sweeps("ordered", EXE, METHODS, cases, prepare, action == "measure")
