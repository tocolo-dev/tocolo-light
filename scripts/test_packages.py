"""Test the native ZIP, wheel and npm tarball in fresh, isolated environments."""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from html import escape
from pathlib import Path

from check_links import check_packaged_links
from package import (
    CLI, DIST, LIB, NATIVE_SOURCES, ROOT, TARGET, VERSION, host_tag,
    native_sources, require_checks, wheel_platform,
)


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
        required.update(NATIVE_SOURCES)
        if sys.platform == "win32":
            required.add("lib/tocolo_light.dll.lib")
        for member in sorted(required):
            if member not in archive.namelist() or not archive.getinfo(member).file_size:
                raise SystemExit(f"Missing or empty native archive member {member}")
        assert sorted(archive.namelist()) == sorted(required), "Unexpected or duplicate native ZIP member"
        check_packaged_links(archive.namelist(), archive.read)
        for name, source in native_sources().items():
            assert archive.read(name) == source.read_bytes(), f"Stale native member {name}"
            expected_mode = 0o755 if name in ("bin/" + CLI, "lib/" + LIB) else 0o644
            assert archive.getinfo(name).external_attr >> 16 == 0o100000 | expected_mode, name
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
        template = (ROOT / "packaging/tocolo-light.pc.in").read_text(encoding="utf-8")
        assert pc_text == template.replace("@VERSION@", VERSION), "Stale pkg-config file"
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
    # A native archive must work in independent C11 and C++17 programs.
    # Neither compile nor load against the build tree.
    if sys.platform == "win32":
        shutil.copyfile(directory / "lib" / LIB, directory / LIB)
    for suffix, driver, std in [("c", "cc", "c11"), ("cpp", "c++", "c++17")]:
        source = ROOT / f"tests/native.{suffix}"
        program = f"native_test_{suffix}"
        if sys.platform == "win32":
            program += ".exe"
            run(
                "cl", "/nologo", f"/std:{std}", "/utf-8", "/EHsc" if suffix == "cpp" else "/TC",
                "/Iinclude", source, f"/Fe:{program}",
                "/link", str(Path("lib") / "tocolo_light.dll.lib"),
                cwd=directory,
            )
        else:
            run(
                driver, f"-std={std}", "-Iinclude", source, "-Llib", "-ltocolo_light",
                f"-Wl,-rpath,{directory / 'lib'}", "-o", program, cwd=directory,
            )
        inputs = ["tests/contract.tsv"] if suffix == "cpp" else []
        run(directory / program, *inputs, cwd=directory)
    print("Native archive OK", flush=True)


def code_example(path, language):
    source = (ROOT / path).read_text(encoding="utf-8")
    fences = "\x60" * 3
    example = source.split(f"{fences}{language}\n", 1)[1].split(f"\n{fences}", 1)[0]
    assert example.strip()
    return example


def verify_wheel(path, backend):
    info = f"tocolo_light-{VERSION}.dist-info"
    tag = path.name.removeprefix(f"tocolo_light-{VERSION}-").removesuffix(".whl")
    with zipfile.ZipFile(path) as archive:
        expected = {
            "tocolo_light/__init__.py", "tocolo_light/py.typed", "tocolo_light/" + LIB,
            f"{info}/WHEEL", f"{info}/METADATA", f"{info}/RECORD",
            f"{info}/licenses/LICENSE", f"{info}/licenses/NOTICE",
        }
        if backend == "abi3":
            ext = "_accelerator.pyd" if sys.platform == "win32" else "_accelerator.abi3.so"
            expected.add("tocolo_light/" + ext)
        assert sorted(archive.namelist()) == sorted(expected)
        for name in ("__init__.py", "py.typed"):
            source = ROOT / "bindings/python/tocolo_light" / name
            assert archive.read("tocolo_light/" + name) == source.read_bytes(), f"Stale {name}"
        assert archive.read("tocolo_light/" + LIB) == (TARGET / "release" / LIB).read_bytes(), "Stale library"
        assert f"Tag: {tag}" in archive.read(f"{info}/WHEEL").decode().splitlines()
        metadata = archive.read(f"{info}/METADATA").decode()
        assert f"Version: {VERSION}" in metadata.splitlines()
        assert metadata.endswith((ROOT / "bindings/python/README.md").read_text(encoding="utf-8"))
        for notice in ("LICENSE", "NOTICE"):
            assert archive.read(f"{info}/licenses/{notice}") == (ROOT / notice).read_bytes()
        record = f"{info}/RECORD"
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        assert sorted(row[0] for row in rows) == sorted(expected)
        for name, digest, size in rows:
            if name == record:
                assert digest == size == ""
                continue
            data = archive.read(name)
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            assert digest == "sha256=" + encoded and size == str(len(data)), name


def check_manylinux(report, tag):
    # A successful 'auditwheel show' also prints reports for wheels that
    # require a newer libc or that only qualify for a generic Linux tag.
    match = re.search(r'is consistent with the following platform tag: "([^"]+)"', " ".join(report.split()))
    found = match and re.fullmatch(r"manylinux_2_(\d+)_(x86_64|aarch64)", match[1])
    if not found or int(found[1]) > 28 or tag != f"manylinux_2_28_{found[2]}":
        raise ValueError(f"auditwheel did not establish compatibility with {tag}")


def verify_web(tarball):
    src = ROOT / "bindings/js"
    engine = (src / "engine.js").read_text(encoding="utf-8")
    esm = (src / "browser.js").read_text(encoding="utf-8")
    cjs = (src / "node.cjs").read_text(encoding="utf-8")
    html = (DIST / "tocolo-light.html").read_text(encoding="utf-8")
    notices = {name: (ROOT / name).read_bytes() for name in ("LICENSE", "NOTICE")}
    with tarfile.open(tarball) as archive:
        manifest = json.loads((src / "package.json").read_text(encoding="utf-8"))
        assert json.loads(archive.extractfile("package/package.json").read()) == manifest
        expected = ["package.json", "LICENSE", "README.md", *manifest["files"]]
        assert sorted(archive.getnames()) == sorted("package/" + name for name in expected)
        assert all(member.isfile() for member in archive)
        check_packaged_links(expected, lambda name: archive.extractfile("package/" + name).read())
        for name, data in notices.items():
            assert archive.extractfile("package/" + name).read() == data
            assert escape(data.decode().replace("\r\n", "\n"), quote=False) in html
        assert archive.extractfile("package/README.md").read() == (src / "README.md").read_bytes()
        for entry, suffix, limit in (("index", "", 8), ("universal", "-universal", 1)):
            types = (src / f"{entry}.d.ts").read_bytes()
            for ext in ("ts", "cts"):
                assert archive.extractfile(f"package/{entry}.d.{ext}").read() == types, entry
            wasm = DIST / f"tocolo-light{suffix}-{VERSION}.wasm"
            data = wasm.read_bytes()
            assert data.startswith(b"\0asm\x01\0\0\0") and len(data) < limit * 1024**2, wasm
            assert all(payload in data for payload in notices.values()), wasm
            if suffix:
                assert len(gzip.compress(data, 9)) < 1024**2
            embedded = base64.b64encode(data).decode("ascii")
            loader = archive.extractfile(f"package/{entry}.js").read().decode().replace("\r\n", "\n")
            common = archive.extractfile(f"package/{entry}.cjs").read().decode().replace("\r\n", "\n")
            expected_esm = esm.replace("__TOCOLO_LIGHT_WASM__", embedded) + engine
            expected_cjs = cjs.replace('"index.js"', f'"{entry}.js"') + engine
            assert loader.startswith(expected_esm + "\nexport "), f"Stale {entry}.js"
            assert common.startswith(expected_cjs + "\nmodule.exports = "), f"Stale {entry}.cjs"
            assert loader.count(embedded) == 1, f"Wasm payload mismatch in {entry}.js"
            if not suffix:
                assert expected_esm in html, "Stale playground engine"
                assert html.count(embedded) == 1, "Playground Wasm payload mismatch"


def check_wheel_install(cwd, executable, portable, has_fast, require_abi3):
    """Install portable directly, then let pip choose from both real wheels."""
    cwd.mkdir()
    run(executable, "-I", "-m", "venv", "venv", cwd=cwd)
    python = cwd / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    cases = [([portable], "portable")]
    if has_fast:
        # The cp310-abi3 wheel targets regular CPython. Free-threaded
        # interpreters should pick the py3-none package on the same platform.
        command = (
            "import sys, sysconfig; "
            "print(int(sys.implementation.name == 'cpython' and "
            "not sysconfig.get_config_var('Py_GIL_DISABLED')))"
        )
        use_abi3 = subprocess.check_output([python, "-I", "-c", command], text=True).strip() == "1"
        if require_abi3 and not use_abi3:
            raise SystemExit("--require-abi3 needs a standard CPython interpreter")
        cases.append((
            [f"--find-links={portable.parent}", f"tocolo-light=={VERSION}"],
            "abi3" if use_abi3 else "portable",
        ))
    for source, backend in cases:
        run(
            python, "-I", "-m", "pip", "install", "--no-index", "--no-deps",
            "--force-reinstall", *source, cwd=cwd,
        )
        run(python, "-I", "-m", "pip", "check", cwd=cwd)
        run(python, "-I", ROOT / "tests/python.py", backend, cwd=cwd)
        run(python, "-I", ROOT / "tests/integrations.py", cwd=cwd)
        example = cwd / "example.py"
        for path in ("README.md", "bindings/python/README.md", "docs/bindings.md"):
            example.write_text(code_example(path, "python"), encoding="utf-8")
            run(python, "-I", example, cwd=cwd)


def main():
    require_checks()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["all", "native", "python", "js"], default="all"
    )
    parser.add_argument("--platform-tag", help="Check the wheels built with this explicit platform tag")
    parser.add_argument("--require-abi3", action="store_true", help="Require an accelerator wheel")
    parser.add_argument(
        "--also-python", action="append", default=[], type=Path, metavar="EXECUTABLE",
        help="Repeat installed wheel checks in another local interpreter (repeatable)",
    )
    args = parser.parse_args()

    if (args.platform_tag is not None or args.require_abi3 or args.also_python) and args.only not in ("all", "python"):
        parser.error("wheel options require Python tests")
    os.environ.pop("TOCOLO_LIGHT_LIBRARY", None)
    tarball = DIST / f"tocolo-light-{VERSION}.tgz"
    if args.only in ("all", "js"):
        verify_web(tarball)
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET) as directory:
        cwd = Path(directory)
        if args.only in ("all", "native"):
            native(cwd)
        if args.only in ("all", "python"):
            wheel_tag = wheel_platform(args.platform_tag)
            wheel = DIST / f"tocolo_light-{VERSION}-py3-none-{wheel_tag}.whl"
            wheels = [(wheel, "portable")]
            fast = DIST / f"tocolo_light-{VERSION}-cp310-abi3-{wheel_tag}.whl"
            if args.require_abi3 and not fast.is_file():
                raise SystemExit(f"Missing required wheel {fast.name}")
            if fast.is_file():
                wheels.append((fast, "abi3"))
            candidates = cwd / "wheels"
            candidates.mkdir()
            for path, backend in wheels:
                verify_wheel(path, backend)
                if wheel_tag.startswith("manylinux_"):
                    report = subprocess.check_output(["auditwheel", "show", path], text=True, stderr=subprocess.STDOUT)
                    print(report, flush=True)
                    check_manylinux(report, wheel_tag)
                shutil.copyfile(path, candidates / path.name)
            for i, exe in enumerate([Path(sys.executable), *args.also_python]):
                check_wheel_install(
                    cwd / f"install-{i}", exe.absolute(), candidates / wheel.name,
                    len(wheels) == 2, args.require_abi3 and i == 0,
                )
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
            for path in ("README.md", "bindings/js/README.md", "docs/bindings.md", "docs/integrations.md"):
                (cwd / "example.mjs").write_text(code_example(path, "js"), encoding="utf-8")
                run("node", "example.mjs", cwd=cwd)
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
