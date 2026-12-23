"""Build local distribution files. Runs no publish or upload commands."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
LIB = {"darwin": "libtocolo_light.dylib", "win32": "tocolo_light.dll"}.get(
    sys.platform, "libtocolo_light.so"
)
CLI = "tocolo-light.exe" if sys.platform == "win32" else "tocolo-light"


def cargo(*args, env=None):
    subprocess.run(
        ["cargo", "build", "--locked", *args],
        cwd=ROOT,
        check=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(TARGET), **(env or {})),
    )


def host_tag():
    arch = platform.machine().lower()
    if sys.platform == "darwin":
        # Never claim an older deployment target than the actual Mach-O.
        load = subprocess.check_output(
            ["otool", "-l", TARGET / "release" / LIB], text=True
        )
        version = next(
            line for line in load.splitlines() if line.strip().startswith("minos ")
        )
        major, minor = version.split()[1].split(".")[:2]
        return f"macosx_{major}_{minor}_{arch}"
    if sys.platform == "win32":
        return {"amd64": "win_amd64", "arm64": "win_arm64", "x86": "win32"}[arch]
    if sys.platform.startswith("linux"):
        return "linux_" + arch
    raise SystemExit("No native package tag for this host")


def accelerator():
    if sys.implementation.name != "cpython" or sysconfig.get_config_var(
        "Py_GIL_DISABLED"
    ):
        raise SystemExit("Build abi3 with a standard CPython interpreter")
    if sys.platform == "win32":
        with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
            path = Path(tmp) / "_accelerator.pyd"
            py_libs = Path(sys.base_prefix) / "libs"
            subprocess.run(
                [
                    "cl",
                    "/nologo",
                    "/O2",
                    "/LD",
                    "/W3",
                    f"/I{sysconfig.get_path('include')}",
                    f"/I{ROOT / 'bindings/include'}",
                    str(ROOT / "bindings/python/accelerator.c"),
                    f"/Fe:{path}",
                    "/link",
                    f"/LIBPATH:{py_libs}",
                    f"/LIBPATH:{TARGET / 'release'}",
                    "python3.lib",
                    "tocolo_light.dll.lib",
                ],
                check=True,
                cwd=tmp,
            )
            return "_accelerator.pyd", path.read_bytes()
    if sys.platform == "darwin":
        major, minor = host_tag().split("_")[1:3]
        flags = [
            "-bundle",
            "-undefined",
            "dynamic_lookup",
            "-Wl,-rpath,@loader_path",
            f"-mmacosx-version-min={major}.{minor}",
        ]
    elif sys.platform.startswith("linux"):
        flags = ["-shared", "-Wl,-rpath,$ORIGIN"]
    else:
        raise SystemExit("Use the portable ctypes wheel on this platform")
    with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
        path = Path(tmp) / "_accelerator.abi3.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-fPIC",
                "-fvisibility=hidden",
                "-Wall",
                "-Wextra",
                "-Werror",
                *flags,
                "-I",
                sysconfig.get_path("include"),
                "-I",
                ROOT / "bindings/include",
                ROOT / "bindings/python/accelerator.c",
                "-L",
                TARGET / "release",
                "-ltocolo_light",
                "-o",
                path,
            ],
            check=True,
        )
        return "_accelerator.abi3.so", path.read_bytes()


def wheel(abi3=False, platform_tag=None):
    tag = ("cp310-abi3-" if abi3 else "py3-none-") + (platform_tag or host_tag())
    name = "tocolo_light"
    info = f"{name}-{VERSION}.dist-info"
    src = ROOT / "bindings/python"
    files = {
        f"{name}/{file}": (src / name / file).read_bytes()
        for file in ["__init__.py", "py.typed"]
    }
    assert f'__version__ = "{VERSION}"'.encode() in files[f"{name}/__init__.py"]
    files[f"{name}/{LIB}"] = (TARGET / "release" / LIB).read_bytes()
    if abi3:
        ext_name, ext_bytes = accelerator()
        files[f"{name}/{ext_name}"] = ext_bytes
    for file in ["LICENSE", "NOTICE"]:
        files[f"{info}/licenses/{file}"] = (ROOT / file).read_bytes()
    files[f"{info}/METADATA"] = (
        f"""Metadata-Version: 2.4
Name: tocolo-light
Version: {VERSION}
Summary: Fast offline token estimates for UTF-8 text, chat messages, and multimodal metadata
Home-page: https://tocolo-dev.github.io/tocolo-light/
Project-URL: Repository, https://github.com/tocolo-dev/tocolo-light
Project-URL: Documentation, https://github.com/tocolo-dev/tocolo-light/tree/main/docs
License-Expression: MIT
License-File: LICENSE
License-File: NOTICE
Requires-Python: >=3.10
Description-Content-Type: text/markdown

"""
        + (src / "README.md").read_text(encoding="utf-8")
    ).encode()
    files[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: tocolo-light\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
    )
    records = io.StringIO(newline="")
    writer = csv.writer(records)
    for path, body in files.items():
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
        )
        writer.writerow([path, "sha256=" + digest, len(body)])
    writer.writerow([f"{info}/RECORD", "", ""])
    files[f"{info}/RECORD"] = records.getvalue().encode()
    path = DIST / f"{name}-{VERSION}-{tag}.whl"
    with zipfile.ZipFile(path, "w") as z:
        for file, body in files.items():
            info_entry = zipfile.ZipInfo(file)
            mode = 0o755 if file.endswith((".so", ".dylib", ".pyd", ".dll")) else 0o644
            info_entry.external_attr = (0o100000 | mode) << 16
            z.writestr(info_entry, body, compress_type=zipfile.ZIP_DEFLATED)
    return path


def native():
    path = DIST / f"tocolo-light-{VERSION}-{host_tag()}.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(TARGET / "release" / CLI, "bin/" + CLI)
        z.write(TARGET / "release" / LIB, "lib/" + LIB)
        if sys.platform == "win32":
            implib = TARGET / "release" / "tocolo_light.dll.lib"
            if not implib.is_file() or implib.stat().st_size == 0:
                raise SystemExit(f"Missing or empty Windows import library {implib}")
            z.write(implib, "lib/tocolo_light.dll.lib")
        for file in ["LICENSE", "NOTICE", "README.md", "lab/README.md"]:
            z.write(ROOT / file, file)
        for file in sorted((ROOT / "docs").glob("*")):
            if file.is_file() and not file.name.startswith("."):
                z.write(file, file.relative_to(ROOT))
        for lane in ["go", "swift", "dotnet", "ruby", "jvm"]:
            for file in sorted((ROOT / "bindings" / lane).rglob("*")):
                if file.is_file() and not any(
                    p.startswith(".") or p in ("target", "bin", "obj")
                    for p in file.relative_to(ROOT).parts
                ):
                    z.write(file, file.relative_to(ROOT))
        z.write(ROOT / "tests/contract.tsv", "tests/contract.tsv")
        z.write(ROOT / "bindings/include/tocolo_light.h", "include/tocolo_light.h")
        z.write(ROOT / "bindings/cpp/tocolo_light.hpp", "include/tocolo_light.hpp")
        pc = (ROOT / "packaging/tocolo-light.pc.in").read_text(encoding="utf-8").replace("@VERSION@", VERSION)
        pc_info = zipfile.ZipInfo("lib/pkgconfig/tocolo-light.pc")
        pc_info.external_attr = (0o100000 | 0o644) << 16
        z.writestr(pc_info, pc, compress_type=zipfile.ZIP_DEFLATED)
        z.write(
            ROOT / "packaging/TocoloLightConfig.cmake",
            "lib/cmake/TocoloLight/TocoloLightConfig.cmake",
        )
    return path


def javascript():
    flags = os.environ.get("RUSTFLAGS", "") + " -C link-arg=--export=__heap_base"
    # Build the ultra-slim edge universal-only WASM (~310.5 KiB raw / ~190.8 KiB gz9)
    # for Cloudflare Workers Free Tier, Vercel Edge, and lightweight frontends!
    cargo(
        "--profile",
        "wasm",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "tocolo-light-native",
        "--no-default-features",
        "--features",
        "universal-only",
        env={"RUSTFLAGS": flags.strip()},
    )
    u_wasm = TARGET / "wasm32-unknown-unknown/wasm/tocolo_light.wasm"
    u_binary = u_wasm.read_bytes()
    assert len(u_binary) < 1024 * 1024, (
        f"universal-only WASM ({len(u_binary)} B) exceeds 1 MiB edge budget"
    )
    shutil.copyfile(u_wasm, DIST / f"tocolo-light-universal-{VERSION}.wasm")
    # Build the full v1+v3 WASM (~7.08 MiB, cleanly under V8's 8 MiB sync-compile cap)
    # so Node, browser bundles (index.js), AND playground HTML all ship
    # full all-26 + Universal unified estimation synchronously!
    cargo(
        "--profile",
        "wasm",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "tocolo-light-native",
        env={"RUSTFLAGS": flags.strip()},
    )
    wasm = TARGET / "wasm32-unknown-unknown/wasm/tocolo_light.wasm"
    binary = wasm.read_bytes()
    assert len(binary) < 8 * 1024 * 1024, f"v1+v3 WASM ({len(binary)} B) exceeds V8 8 MiB sync cap"
    shutil.copyfile(wasm, DIST / f"tocolo-light-{VERSION}.wasm")
    src = ROOT / "bindings/js"
    js = (src / "engine.js").read_text(encoding="utf-8")
    browser = (src / "browser.js").read_text(encoding="utf-8").replace(
        "__TOCOLO_LIGHT_WASM__", base64.b64encode(binary).decode()
    )
    u_browser = (src / "browser.js").read_text(encoding="utf-8").replace(
        "__TOCOLO_LIGHT_WASM__", base64.b64encode(u_binary).decode()
    )
    template = (ROOT / "examples/playground.html").read_text(encoding="utf-8")
    examples = (
        (ROOT / "examples/samples.json")
        .read_text(encoding="utf-8")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    html = template.replace("/* __ENGINE__ */", browser + js).replace(
        "/* __SAMPLES__ */ []", examples
    )
    (DIST / "tocolo-light.html").write_text(html, encoding="utf-8")
    names = "{ Estimator, Stream, Fragment, MediaEstimator, V1Estimator, estimate, tokens, tokensBatch, tokensRange, tokensRangeBatch, estimateV1, families }"
    universal_names = "{ Estimator, Stream, Fragment, MediaEstimator, estimate, tokens, tokensBatch, families }"
    assert json.loads((src / "package.json").read_text(encoding="utf-8"))["version"] == VERSION
    with tempfile.TemporaryDirectory(dir=TARGET) as directory:
        stage = Path(directory)
        for filename in ["LICENSE", "NOTICE"]:
            shutil.copyfile(ROOT / filename, stage / filename)
        for filename in ["README.md", "package.json", "index.d.ts", "universal.d.ts"]:
            shutil.copyfile(src / filename, stage / filename)
        shutil.copyfile(src / "index.d.ts", stage / "index.d.cts")
        shutil.copyfile(src / "universal.d.ts", stage / "universal.d.cts")
        (stage / "index.js").write_text(browser + js + f"\nexport {names};\n", encoding="utf-8")
        (stage / "universal.js").write_text(u_browser + js + f"\nexport {universal_names};\n", encoding="utf-8")
        node_cjs = (src / "node.cjs").read_text(encoding="utf-8")
        (stage / "index.cjs").write_text(
            node_cjs + js + f"\nmodule.exports = {names};\n", encoding="utf-8"
        )
        (stage / "universal.cjs").write_text(
            node_cjs.replace('"index.js"', '"universal.js"')
            + js
            + f"\nmodule.exports = {universal_names};\n", encoding="utf-8"
        )
        subprocess.run(
            [
                "npm.cmd" if os.name == "nt" else "npm",
                "pack",
                "--offline",
                "--ignore-scripts",
                "--pack-destination",
                DIST,
            ],
            cwd=stage,
            check=True,
            env=dict(os.environ, npm_config_cache=str(TARGET / "npm-cache")),
        )
    return DIST / f"tocolo-light-{VERSION}.tgz"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["js", "python", "native", "all"], default="all"
    )
    parser.add_argument(
        "--abi3",
        action="store_true",
        help="also build a CPython 3.10+ accelerator wheel (macOS, Linux, or Windows MSVC)",
    )
    parser.add_argument(
        "--platform-tag",
        default=None,
        help="override the Python wheel platform tag (e.g. manylinux_2_28_x86_64)",
    )
    args = parser.parse_args()
    if args.abi3 and args.only not in ("all", "python"):
        parser.error("--abi3 requires the Python build")
    DIST.mkdir(exist_ok=True)
    TARGET.mkdir(exist_ok=True)
    artifacts = []
    if args.only != "js":
        cargo("--release", "-p", "tocolo-light-native", "-p", "tocolo-light")
        if args.only != "native":
            artifacts.append(wheel(platform_tag=args.platform_tag))
            if args.abi3:
                artifacts.append(wheel(abi3=True, platform_tag=args.platform_tag))
        if args.only != "python":
            artifacts.append(native())
    if args.only in ("all", "js"):
        artifacts.append(javascript())
        artifacts.append(DIST / "tocolo-light.html")
        artifacts.append(DIST / f"tocolo-light-{VERSION}.wasm")
        artifacts.append(DIST / f"tocolo-light-universal-{VERSION}.wasm")
    for path in artifacts:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)


if __name__ == "__main__":
    main()
