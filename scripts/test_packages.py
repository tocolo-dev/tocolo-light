"""Test the native ZIP, wheel and npm tarball in fresh, isolated environments."""

import argparse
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
            "lib/pkgconfig/tocolo-light.pc",
            "lib/cmake/TocoloLight/TocoloLightConfig.cmake",
            "include/tocolo_light.h",
            "include/tocolo_light.hpp",
            "tests/contract.tsv",
            "LICENSE",
            "NOTICE",
        }
        if os.name == "nt":
            required.add("lib/tocolo_light.dll.lib")
        if sys.platform == "win32":
            required.add("lib/tocolo_light.dll.lib")
        for member in sorted(required):
            if member not in archive.namelist() or not archive.getinfo(member).file_size:
                raise SystemExit(f"Missing or empty native archive member {member}")
        for member in archive.infolist():
            parts = Path(member.filename).parts
            assert not Path(member.filename).is_absolute()
            assert all(
                p not in ("..", "target", ".git", "obj", "__pycache__", ".DS_Store")
                for p in parts
            )
        assert (
            archive.read("tests/contract.tsv")
            == (ROOT / "tests/contract.tsv").read_bytes()
        )
        pc_text = archive.read("lib/pkgconfig/tocolo-light.pc").decode("utf-8")
        assert f"Version: {VERSION}" in pc_text and "@VERSION@" not in pc_text
        cmake_text = archive.read("lib/cmake/TocoloLight/TocoloLightConfig.cmake").decode("utf-8")
        assert "TocoloLight::tocolo_light" in cmake_text and LIB in cmake_text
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
        "mode": "selective",
        "method": "tocolo-light-v3",
        "quality": "estimate",
        "total_bytes": 11,
        "sampled_bytes": 11,
        "sampled": False,
    }
    legacy = json.loads(
        subprocess.check_output(
            [counter, "--v1", "--json", "-m", "gpt-4o", "hello world"], cwd=directory
        )
    )
    assert legacy == {**data, "mode": "balanced", "method": "tocolo-light-v1"}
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
    elif sys.platform == "win32":
        # Link from the kit and load only the DLL next to the executable.
        program = directory / "native_test.exe"
        shutil.copyfile(directory / "lib" / LIB, directory / LIB)
        run(
            "cl", "/nologo", "/std:c++17", "/utf-8", "/EHsc",
            "/Iinclude", ROOT / "tests/native.cpp", "/Fe:native_test.exe",
            "/link", str(Path("lib") / "tocolo_light.dll.lib"),
            cwd=directory,
        )
        run(program, "tests/contract.tsv", cwd=directory)
    print("Native archive OK", flush=True)


def main():
    import gzip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["all", "native", "python", "js"], default="all"
    )
    parser.add_argument("--platform-tag", help="Check the wheels built with this explicit platform tag")
    parser.add_argument("--require-abi3", action="store_true", help="Require an accelerator wheel")
    args = parser.parse_args()

    os.environ.pop("TOCOLO_LIGHT_LIBRARY", None)
    if args.only in ("all", "js"):
        full_wasm = DIST / f"tocolo-light-{VERSION}.wasm"
        if full_wasm.exists():
            raw_full = full_wasm.read_bytes()
            assert len(raw_full) < 8 * 1024 * 1024, (
                f"full WASM raw {len(raw_full)} >= 8 MiB V8 sync-compile limit"
            )
        u_wasm = DIST / f"tocolo-light-universal-{VERSION}.wasm"
        if u_wasm.exists():
            raw = u_wasm.read_bytes()
            gz = gzip.compress(raw, 9)
            assert len(raw) < 1024 * 1024, f"universal WASM raw {len(raw)} >= 1 MiB"
            assert len(gz) < 1024 * 1024, f"universal WASM gz {len(gz)} >= 1 MiB"
    wheel_tag = args.platform_tag or host_tag()
    wheel = DIST / f"tocolo_light-{VERSION}-py3-none-{wheel_tag}.whl"
    tarball = DIST / f"tocolo-light-{VERSION}.tgz"
    with tempfile.TemporaryDirectory(dir=TARGET) as directory:
        cwd = Path(directory)
        if args.only in ("all", "native"):
            native(cwd)
        if args.only in ("all", "python"):
            run(sys.executable, "-m", "venv", "venv", cwd=cwd)
            python = (
                cwd / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            )
            wheels = [(wheel, "portable")]
            fast = DIST / f"tocolo_light-{VERSION}-cp310-abi3-{wheel_tag}.whl"
            if args.require_abi3 and not fast.is_file():
                raise SystemExit(f"Missing required wheel {fast.name}")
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
        if args.only in ("all", "js"):
            (cwd / "package.json").write_text('{"name":"light-tests","private":true}')
            npm = "npm.cmd" if os.name == "nt" else "npm"
            deps = [tarball]
            if ts_tgz := os.environ.get("TYPESCRIPT_TGZ"):
                deps.append(Path(ts_tgz).resolve())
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
