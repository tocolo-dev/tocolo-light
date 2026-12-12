"""Stage a native library or build Python and Node packages in dist/."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
LIB = {"win32": "lexcount.dll", "darwin": "liblexcount.dylib"}.get(
    sys.platform, "liblexcount.so"
)


def _runtime_dep_ids(metadata):
    """Collect active runtime + build dependency package IDs, excluding dev-only dependencies."""
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    root = metadata["resolve"].get("root")
    if root not in nodes:
        return set(nodes)
    seen = {root}
    queue = deque([root])
    while queue:
        node = nodes.get(queue.popleft())
        if not node:
            continue
        for dep in node.get("deps", []):
            kinds = dep.get("dep_kinds") or []
            if kinds and all(k.get("kind") == "dev" for k in kinds):
                continue
            pkg = dep["pkg"]
            if pkg not in seen:
                seen.add(pkg)
                queue.append(pkg)
    return seen


def licenses(metadata):
    parts = [
        (ROOT / "NOTICE").read_text(encoding="utf-8"),
        (ROOT / "LICENSE").read_text(encoding="utf-8"),
    ]
    for path in sorted((ROOT / "docs/licenses").glob("*.txt")):
        parts.extend([path.name, path.read_text(encoding="utf-8")])
    active = _runtime_dep_ids(metadata)
    for p in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
        if p["id"] not in active or p["source"] is None:
            continue
        directory = Path(p["manifest_path"]).parent
        repo = p.get("repository") or p.get("homepage") or "N/A"
        parts.append(
            f"{p['name']} {p['version']}  |  {p['license']}  |  {repo}"
        )
        seen_files = set()
        for file in sorted(directory.iterdir()):
            if file.is_file() and file.name.upper().startswith(
                ("LICENSE", "COPYING", "NOTICE", "UNLICENSE", "LICENCE")
            ):
                resolved = file.resolve()
                if resolved not in seen_files:
                    seen_files.add(resolved)
                    parts.append(file.read_text(encoding="utf-8", errors="replace"))
        if p["name"] == "sentencepiece-sys":
            # The statically linked C++ runtime vendors additional third-party code.
            for file in sorted((directory / "source").rglob("LICENSE")):
                parts.extend(
                    [
                        str(file.relative_to(directory)),
                        file.read_text(encoding="utf-8", errors="replace"),
                    ]
                )
        for subdir in ("licenses", "LICENSES"):
            sub_path = directory / subdir
            if not sub_path.is_dir():
                continue
            for file in sorted(sub_path.glob("*")):
                if file.is_file():
                    resolved = file.resolve()
                    if resolved not in seen_files:
                        seen_files.add(resolved)
                        parts.append(file.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts).encode("utf-8")


def wheel(native, notices, *, accelerated=False):
    pyproject = tomllib.loads(
        (ROOT / "bindings/python/pyproject.toml").read_text(encoding="utf-8")
    )
    if pyproject["project"]["version"] != VERSION:
        raise ValueError("pyproject.toml version mismatch")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    if sys.platform == "darwin":
        # A universal Python interpreter can load a single-architecture dylib locally.
        load_commands = subprocess.check_output(["otool", "-l", str(native)], text=True)
        minimum = re.search(r"\bminos (\d+)\.(\d+)", load_commands) or re.search(
            r"LC_VERSION_MIN_MACOSX\b[\s\S]*?\bversion (\d+)\.(\d+)", load_commands
        )
        if minimum is None:
            raise RuntimeError("Missing Mach-O deployment target")
        archs = subprocess.check_output(["lipo", "-archs", str(native)], text=True).split()
        arch = "universal2" if len(archs) > 1 else (archs[0] if archs else platform.machine())
        tag = f"macosx_{minimum[1]}_{minimum[2]}_{arch}"
    suffix = f"cp310-abi3-{tag}" if accelerated else f"py3-none-{tag}"
    library = "_accelerated.abi3.so" if accelerated else LIB
    stem = f"lexcount_native-{VERSION}"
    dist_info = f"{stem}.dist-info"
    project = pyproject["project"]
    keywords = ",".join(project.get("keywords", []))
    classifiers = "".join(
        f"Classifier: {c}\n" for c in project.get("classifiers", [])
    )
    requires_dist = "".join(
        f"Requires-Dist: {dep}\n" for dep in project.get("dependencies", [])
    )
    license_expr = project.get("license", "MIT")
    if isinstance(license_expr, dict):
        license_expr = license_expr.get("text", "MIT")
    metadata_headers = (
        f"Metadata-Version: 2.4\n"
        f"Name: {project.get('name', 'lexcount-native')}\n"
        f"Version: {VERSION}\n"
        f"Requires-Python: {project.get('requires-python', '>=3.10')}\n"
        + requires_dist
        + f"License-Expression: {license_expr}\n"
        f"License-File: LICENSE\n"
        f"License-File: THIRD_PARTY.txt\n"
        f"Summary: {project.get('description', 'In-process Rust token counting, budgeting, profiling, and cost estimation')}\n"
        + (f"Keywords: {keywords}\n" if keywords else "")
        + classifiers
        + "Description-Content-Type: text/markdown\n\n"
    )
    files = {
        "lexcount/__init__.py": (
            ROOT / "bindings/python/lexcount/__init__.py"
        ).read_bytes(),
        "lexcount/cache.py": (
            ROOT / "bindings/python/lexcount/cache.py"
        ).read_bytes(),
        "lexcount/_abi.py": (ROOT / "bindings/python/lexcount/_abi.py").read_bytes(),
        "lexcount/types.py": (ROOT / "bindings/python/lexcount/types.py").read_bytes(),
        "lexcount/py.typed": b"",
        "lexcount/__init__.pyi": (
            ROOT / "bindings/python/lexcount/__init__.pyi"
        ).read_bytes(),
        f"lexcount/{library}": native.read_bytes(),
        f"{dist_info}/licenses/LICENSE": (ROOT / "LICENSE").read_bytes(),
        f"{dist_info}/licenses/THIRD_PARTY.txt": notices,
        f"{dist_info}/METADATA": (metadata_headers + readme).encode("utf-8"),
        f"{dist_info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: lexcount\nRoot-Is-Purelib: false\nTag: {suffix}\n".encode(),
    }
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, data in sorted(files.items()):
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        )
        writer.writerow((name, "sha256=" + digest, len(data)))
    writer.writerow((f"{dist_info}/RECORD", "", ""))
    files[f"{dist_info}/RECORD"] = record.getvalue().encode()
    directory = DIST / "accelerated" if accelerated else DIST
    directory.mkdir(exist_ok=True)
    path = directory / f"{stem}-{suffix}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            mode = 0o755 if name == f"lexcount/{library}" else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(info, data)
    print(path)


def node(native, notices):
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        src = ROOT / "bindings/node"
        for f in ("index.js", "index.d.ts", "cache.js", "cache.d.ts"):
            shutil.copy(src / f, stage / f)
        package = json.loads((src / "package.json").read_text(encoding="utf-8"))
        if package["version"] != VERSION:
            raise ValueError("Package version mismatch")
        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("node is required to pack lexcount-native but was not found in PATH")
        host, arch = json.loads(
            subprocess.check_output(
                [node_bin, "-p", "JSON.stringify([process.platform,process.arch])"]
            ).decode("utf-8")
        )
        package.update(os=[host], cpu=[arch])
        (stage / "package.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
        shutil.copy(ROOT / "README.md", stage / "README.md")
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        (stage / "THIRD_PARTY.txt").write_bytes(notices)
        (stage / "native").mkdir()
        dest_lib = stage / "native" / LIB
        shutil.copy2(native, dest_lib)
        if sys.platform != "win32":
            for staged_file in stage.rglob("*"):
                if staged_file.is_file():
                    os.chmod(staged_file, 0o755 if staged_file == dest_lib else 0o644)
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required to pack lexcount-native but was not found in PATH")
        name = json.loads(
            subprocess.check_output(
                [npm, "pack", "--json", "--pack-destination", str(DIST)], cwd=stage
            ).decode("utf-8")
        )[0]["filename"]
        path = DIST / f"lexcount-native-{VERSION}-{host}-{arch}.tgz"
        shutil.move(DIST / name, path)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["wheel", "node", "both", "library", "accelerator"], default="both")
    parser.add_argument(
        "--prebuilt-lib",
        type=Path,
        default=None,
        help="Optional prebuilt native shared library (skips cargo build; useful for manylinux Node packaging)",
    )
    options = parser.parse_args()
    accelerated = options.only == "accelerator"
    build_env = os.environ.copy()
    build_args = ["--features", "ffi,parallel"]
    library = LIB
    link_args = []
    if accelerated:
        if options.prebuilt_lib is not None:
            parser.error("--only accelerator requires building the Python extension")
        if sys.platform not in ("darwin", "linux") or sys.implementation.name != "cpython":
            parser.error("the optional accelerator currently targets CPython on macOS or Linux")
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            parser.error("use the regular wheel on free-threaded Python")
        build_env.update(
            PYO3_PYTHON=sys.executable,
            PYO3_BUILD_EXTENSION_MODULE="1",
            CARGO_TARGET_DIR=str(ROOT / "target/py-accel"),
        )
        build_args = ["--manifest-path", str(ROOT / "bindings/python/accelerator/Cargo.toml")]
        library = "lib_accelerated.dylib" if sys.platform == "darwin" else "lib_accelerated.so"
        if sys.platform == "darwin":
            link_args = ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    if sys.platform == "darwin" and "MACOSX_DEPLOYMENT_TARGET" not in build_env:
        build_env["MACOSX_DEPLOYMENT_TARGET"] = (
            "11.0" if platform.machine() == "arm64" else "10.15"
        )
    if options.prebuilt_lib is None:
        subprocess.run(
            [
                "cargo",
                "rustc" if accelerated else "build",
                "--locked",
                "--release",
                *build_args,
                "--lib",
                *link_args,
            ],
            cwd=ROOT,
            env=build_env,
            check=True,
        )
    host = next(
        line.split(": ", 1)[1]
        for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
        if line.startswith("host:")
    )
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                *build_args,
                "--format-version",
                "1",
                "--filter-platform",
                host,
            ],
            env=build_env,
            cwd=ROOT,
        )
    )
    native = (
        options.prebuilt_lib.resolve()
        if options.prebuilt_lib is not None
        else Path(metadata["target_directory"]) / "release" / library
    )
    DIST.mkdir(exist_ok=True)
    notices = licenses(metadata)
    with tempfile.TemporaryDirectory() as tmp:
        packaged = Path(tmp) / ("_accelerated.abi3.so" if accelerated else LIB)
        shutil.copy2(native, packaged)
        if sys.platform != "win32":
            os.chmod(packaged, 0o755)
        if sys.platform == "darwin":
            subprocess.run(
                ["install_name_tool", "-id", "@rpath/" + packaged.name, packaged], check=True
            )
            subprocess.run(["codesign", "--force", "--sign", "-", packaged], check=True)
        if options.only == "library":
            directory = DIST / "native"
            directory.mkdir(exist_ok=True)
            shutil.copy2(packaged, directory / LIB)
            shutil.copyfile(ROOT / "bindings/include/lexcount.h", directory / "lexcount.h")
            shutil.copyfile(ROOT / "LICENSE", directory / "LICENSE")
            (directory / "THIRD_PARTY.txt").write_bytes(notices)
            if sys.platform == "win32" and native.with_suffix(".dll.lib").is_file():
                shutil.copy2(native.with_suffix(".dll.lib"), directory / "lexcount.dll.lib")
            print(directory / LIB)
        if options.only in ("wheel", "both", "accelerator"):
            wheel(packaged, notices, accelerated=accelerated)
        if options.only in ("node", "both"):
            node(packaged, notices)
