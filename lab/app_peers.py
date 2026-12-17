"""Measure pinned peers in their own runtimes on identical application texts."""

import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from energy import MILLIS, PROCESSES, ROUNDS, meter, observe, put
from four_benchmark import DIR, paths
from peers import CAL_TREE, GO_SRC, HASHES, stage
from profiles import ROOT
from v2_benchmark import TOKENX_SHA

METHODS = {
    "node": ("o200k", ("tokenx",)),
    "python": (
        "o200k",
        ("chars4", "tocount_english", "tocount_all", "tocount_default", "zlogic"),
    ),
    "go": ("kimi", ("bytes4", "chars4", "estimate", "sample")),
}


def fingerprints():
    return {
        "node": {"tokenx": TOKENX_SHA},
        "python": {"calibrator": CAL_TREE, "tocount": HASHES["tocount-v0.5.tar.gz"]},
        "go": {"tokenestimate": HASHES["tokenestimate-v0.1.0.zip"]},
    }


def programs(folder):
    stage(folder)
    py = folder / "python"
    put(
        py,
        (
            "#!/bin/sh\nexec "
            + shlex.join([sys.executable, str(ROOT / "lab/app_peer.py"), str(folder)])
            + ' "$@"\n'
        ).encode(),
    )
    py.chmod(0o755)
    module = "github.com/infinigence/tokenestimate"
    manifest = [
        "module application",
        "go 1.23.11",
        f"require {module} v0.0.0",
        f"replace {module} => {json.dumps(str(folder / GO_SRC))}",
    ]
    put(folder / "go.mod", ("\n".join(manifest) + "\n").encode())
    shutil.copyfile(ROOT / "lab/app_peer.go", folder / "main.go")
    app = folder / "estimate"
    env = dict(
        os.environ,
        GOCACHE=str(ROOT / "target/check/go-cache"),
        GOWORK="off",
        GOPROXY="off",
        GOENV="off",
        GOTOOLCHAIN="local",
        CGO_ENABLED="0",
    )
    subprocess.run(
        ["go", "build", "-mod=readonly", "-o", app, "."],
        cwd=folder,
        env=env,
        check=True,
    )
    return {"go": str(app), "python": str(py), "node": "node"}


def measure(group="applications", destination=DIR, inputs=paths):
    sources = fingerprints()
    read = meter()
    versions = {
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "python": platform.python_version(),
        "go": subprocess.check_output(["go", "version"], text=True).strip(),
    }
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        programs_by_runtime = programs(Path(tmp))
        names = list(METHODS)
        for index in range(PROCESSES):
            for runtime in names[index:] + names[:index]:
                family, methods = METHODS[runtime]
                run = observe(
                    group,
                    programs_by_runtime[runtime],
                    index,
                    read,
                    ROUNDS,
                    MILLIS,
                    inputs(group),
                    methods,
                    family,
                )
                run["tables"] = sources[runtime]
                run["version"] = versions[runtime]
                put(
                    destination / f"peers-{runtime}-{index}.json",
                    json.dumps(run).encode(),
                )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    measure()
