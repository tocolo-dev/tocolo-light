"""Install native distributions in clean consumers, or check release receipts."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from common import ROOT, read, require, sha, write


def revision():
    return (
        os.environ.get("GITHUB_SHA")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    )


def install(archive, out):
    archive = archive.resolve(strict=True)
    env = os.environ.copy()
    for key in (
        "LEXCOUNT_LIBRARY",
        "LEXCOUNT_TEST_CACHE",
        "PYTHONPATH",
        "PYTHONHOME",
        "NODE_PATH",
        "NODE_OPTIONS",
    ):
        env.pop(key, None)
    digest = sha(archive)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()

        def run(*args):
            subprocess.run(args, cwd=root, env=env, check=True)

        if archive.suffix == ".whl":
            run(sys.executable, "-I", "-m", "venv", "venv")
            exe = (
                root
                / "venv"
                / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            )
            run(exe, "-I", "-m", "pip", "install", "--no-index", "--no-deps", archive)
            run(
                exe,
                "-I",
                "-c",
                "import lexcount, pathlib; assert pathlib.Path(lexcount.__file__).resolve().is_relative_to(pathlib.Path.cwd())",
            )
            run(exe, "-I", ROOT / "tests/native_python.py")
            runtime = "python"
            version = platform.python_version()
        else:
            require(
                archive.name.startswith("lexcount-native-")
                and archive.suffix == ".tgz",
                "expected native npm archive",
            )
            npm = shutil.which("npm")
            require(npm, "npm not found")
            (root / "package.json").write_text('{"private":true}')
            run(npm, "install", "--prefix", root, "--no-audit", "--no-fund", archive)
            run(
                "node",
                "-e",
                """const path = require('node:path');
const relative = path.relative(process.cwd(), require.resolve('lexcount-native'));
require('node:assert/strict')(relative.startsWith('node_modules' + path.sep));""",
            )
            run("node", ROOT / "tests/native_node.mjs")
            runtime = "node"
            version = subprocess.check_output(
                ["node", "-v"], cwd=root, env=env, text=True
            ).strip()
    require(digest == sha(archive), "distribution changed during test")
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(machine, machine)
    write(
        out / (archive.name + ".install.json"),
        dict(
            archive=archive.name,
            sha256=digest,
            revision=revision(),
            os=sys.platform,
            arch=arch,
            runtime=runtime,
            version=version,
            status="passed",
        ),
    )


def verify(directory, commit):
    targets = {
        ("darwin", "arm64", "python"): "macosx_",
        ("darwin", "arm64", "node"): "darwin-arm64.tgz",
        ("win32", "x64", "python"): "win_amd64.whl",
        ("win32", "x64", "node"): "win32-x64.tgz",
        ("linux", "x64", "python"): "manylinux_2_28_x86_64",
        ("linux", "x64", "node"): "linux-x64.tgz",
    }
    files = sorted([*directory.glob("*.whl"), *directory.glob("lexcount-native-*.tgz")])
    for archive in files:
        receipt = read(directory / (archive.name + ".install.json"))
        row = receipt["os"], receipt["arch"], receipt["runtime"]
        tag = targets.pop(row, None)
        require(
            tag and tag in archive.name,
            f"unexpected or duplicate target {row} for {archive.name}",
        )
        require(
            archive.suffix == (".whl" if row[2] == "python" else ".tgz"),
            "runtime mismatch",
        )
        require(
            receipt["archive"] == archive.name and receipt["sha256"] == sha(archive),
            f"artifact mismatch {archive.name}",
        )
        require(
            receipt["status"] == "passed"
            and receipt["version"]
            and receipt["revision"] == commit,
            f"stale or failed receipt {archive.name}",
        )
    require(not targets, f"missing native installs: {sorted(targets)}")
    print("All six native distributions match clean-install receipts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "target/installs")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        require(not args.archives, "choose install or verify")
        verify(args.verify, revision())
    else:
        require(args.archives, "supply archives to install")
        for archive in args.archives:
            install(archive, args.out)


if __name__ == "__main__":
    main()
