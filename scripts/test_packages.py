"""Test the native ZIP, wheel and npm tarball in fresh, isolated environments."""

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile
from pathlib import Path

from package import CLI, DIST, LIB, ROOT, TARGET, VERSION, host_tag


def run(*args, cwd):
    subprocess.run(
        args,
        check=True,
        cwd=cwd,
        env=dict(
            os.environ,
            npm_config_cache=str(TARGET / "npm-cache"),
            PIP_DISABLE_PIP_VERSION_CHECK="1",
            PIP_NO_CACHE_DIR="1",
        ),
    )


def native(cwd):
    directory = cwd / "kit"
    path = DIST / f"tocolo-light-{VERSION}-{host_tag()}.zip"
    with zipfile.ZipFile(path) as archive:
        required = {
            "bin/" + CLI,
            "lib/" + LIB,
            "include/tocolo_light.h",
            "include/tocolo_light.hpp",
            "tests/contract.tsv",
            "LICENSE",
            "NOTICE",
        }
        assert required <= set(archive.namelist())
        for member in archive.infolist():
            parts = Path(member.filename).parts
            assert not Path(member.filename).is_absolute()
            assert all(
                p not in ("..", "target", ".git", "obj", "__pycache__") for p in parts
            )
        assert (
            archive.read("tests/contract.tsv")
            == (ROOT / "tests/contract.tsv").read_bytes()
        )
        archive.extractall(directory)
    counter = directory / "bin" / CLI
    if os.name == "posix":
        counter.chmod(0o755)
    data = json.loads(
        subprocess.check_output(
            [counter, "--json", "-m", "gpt-4o", "hello world"], cwd=directory
        )
    )
    assert data == {
        "tokens": 2,
        "family": "o200k",
        "mode": "balanced",
        "method": "tocolo-light-v1",
        "quality": "estimate",
        "total_bytes": 11,
        "sampled_bytes": 11,
        "sampled": False,
    }
    experimental = json.loads(
        subprocess.check_output(
            [counter, "--v2", "--json", "-m", "gpt-4o", "hello world"], cwd=directory
        )
    )
    assert experimental == {**data, "method": "tocolo-light-v2"}
    unified = json.loads(
        subprocess.check_output(
            [counter, "--v3", "--json", "-m", "gpt-4o", "hello world"], cwd=directory
        )
    )
    assert unified == {**data, "mode": "selective", "method": "tocolo-light-v3"}
    if os.name == "posix":
        # Use only the extracted headers, shared library and fixtures.
        program = directory / "native_test"
        run(
            "c++",
            "-std=c++17",
            "-Iinclude",
            ROOT / "tests/native.cpp",
            "-Llib",
            "-ltocolo_light",
            f"-Wl,-rpath,{directory / 'lib'}",
            "-o",
            program,
            cwd=directory,
        )
        run(program, "tests/contract.tsv", cwd=directory)
    print("Native archive OK", flush=True)


def main():
    os.environ.pop("TOCOLO_LIGHT_LIBRARY", None)
    wheel = DIST / f"tocolo_light-{VERSION}-py3-none-{host_tag()}.whl"
    tarball = DIST / f"tocolo-light-{VERSION}.tgz"
    with tempfile.TemporaryDirectory(dir=TARGET) as directory:
        cwd = Path(directory)
        native(cwd)
        run(sys.executable, "-m", "venv", "venv", cwd=cwd)
        python = (
            cwd / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        wheels = [(wheel, "portable")]
        fast = DIST / f"tocolo_light-{VERSION}-cp310-abi3-{host_tag()}.whl"
        if (
            fast.exists()
            and sys.implementation.name == "cpython"
            and not sysconfig.get_config_var("Py_GIL_DISABLED")
        ):
            wheels.append((fast, "abi3"))
        for path, backend in wheels:
            # Install the portable archive directly, then let pip choose the
            # best compatible candidate through the documented local command.
            source = (
                [path]
                if backend == "portable"
                else [f"--find-links={DIST}", f"tocolo-light=={VERSION}"]
            )
            run(
                python,
                "-I",
                "-m",
                "pip",
                "install",
                "--no-index",
                "--no-deps",
                "--force-reinstall",
                *source,
                cwd=cwd,
            )
            run(python, "-I", ROOT / "tests/python.py", backend, cwd=cwd)
        (cwd / "package.json").write_text('{"name":"light-tests","private":true}')
        npm = "npm.cmd" if os.name == "nt" else "npm"
        deps = [tarball]
        if "TYPESCRIPT_TGZ" in os.environ:
            deps.append(Path(os.environ["TYPESCRIPT_TGZ"]).resolve())
        run(
            npm,
            "install",
            "--prefix",
            cwd,
            "--ignore-scripts",
            "--offline",
            "--no-audit",
            "--no-fund",
            *deps,
            cwd=cwd,
        )
        for name in ["js.mjs", "typescript.mts"]:
            shutil.copyfile(ROOT / "tests" / name, cwd / name)
        run("node", "js.mjs", ROOT / "tests/contract.tsv", cwd=cwd)
        if len(deps) > 1:
            run(
                "node",
                "node_modules/typescript/bin/tsc",
                "--strict",
                "--target",
                "es2022",
                "--module",
                "nodenext",
                "typescript.mts",
                cwd=cwd,
            )
            run("node", "typescript.mjs", cwd=cwd)
        else:
            print("Skipped tsc (supply TYPESCRIPT_TGZ)")


if __name__ == "__main__":
    main()
