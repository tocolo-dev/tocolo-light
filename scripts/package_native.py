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
LIB = {"win32": "tocolo.dll", "darwin": "libtocolo.dylib"}.get(
    sys.platform, "libtocolo.so"
)


def _source_paths(env):
    cargo_home = ROOT / (env.get("CARGO_HOME") or Path.home() / ".cargo")
    return {cargo_home: "/cargo", cargo_home.resolve(): "/cargo", ROOT: "/tocolo"}


def package_cargo(env):
    """Keep checkout and Cargo registry paths out of packaged Rust panic strings."""
    flags = [
        f"--remap-path-prefix={path}={label}"
        for path, label in _source_paths(env).items()
    ]
    # Cargo prefers encoded flags to RUSTFLAGS, which itself overrides config.
    # Append through the same channel, keeping paths with spaces a single flag.
    if "CARGO_ENCODED_RUSTFLAGS" in env or "RUSTFLAGS" in env:
        existing = env.get("CARGO_ENCODED_RUSTFLAGS")
        if existing is None:
            existing = "\x1f".join(env["RUSTFLAGS"].split())
        if existing:
            flags.insert(0, existing)
        env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
        return ["cargo"]
    config = "build.rustflags=" + json.dumps(flags, ensure_ascii=False)
    return ["cargo", "--config", config]


def check_build_paths(binary, env):
    # Target-specific Cargo config can override build.rustflags. Verify the
    # final bytes to avoid silently shipping local paths on those machines.
    data = binary.read_bytes()
    for path, label in _source_paths(env).items():
        if path != Path(label) and os.fsencode(str(path) + os.sep) in data:
            raise RuntimeError(
                f"{binary.name} contains a local build path. Check target-specific "
                "Cargo flags or supply them in RUSTFLAGS when packaging."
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
                ("LICENSE", "COPYING", "COPYRIGHT", "NOTICE", "UNLICENSE", "LICENCE")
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


def wheel_metadata(pyproject, readme):
    project = pyproject["project"]
    keywords = ",".join(project.get("keywords", []))
    classifiers = "".join(
        f"Classifier: {c}\n" for c in project.get("classifiers", [])
    )
    project_urls = "".join(
        f"Project-URL: {label}, {url}\n"
        for label, url in project.get("urls", {}).items()
    )
    requires_dist = "".join(
        f"Requires-Dist: {dep}\n" for dep in project.get("dependencies", [])
    )
    license_expr = project.get("license", "MIT")
    if isinstance(license_expr, dict):
        license_expr = license_expr.get("text", "MIT")
    headers = (
        f"Metadata-Version: 2.4\n"
        f"Name: {project.get('name', 'tocolo')}\n"
        f"Version: {project['version']}\n"
        f"Requires-Python: {project['requires-python']}\n"
        + requires_dist
        + f"License-Expression: {license_expr}\n"
        f"License-File: LICENSE\n"
        f"License-File: THIRD_PARTY.txt\n"
        f"Summary: {project.get('description', 'In-process Rust token counting, budgeting, profiling, and cost estimation')}\n"
        + (f"Keywords: {keywords}\n" if keywords else "")
        + project_urls
        + classifiers
        + "Description-Content-Type: text/markdown\n\n"
    )
    return headers + readme


def wheel(native, notices, *, accelerated, directory):
    pyproject = tomllib.loads(
        (ROOT / "bindings/python/pyproject.toml").read_text(encoding="utf-8")
    )
    if pyproject["project"]["version"] != VERSION:
        raise ValueError("pyproject.toml version mismatch")
    readme_spec = pyproject["project"].get("readme", "README.md")
    readme_rel = readme_spec["file"] if isinstance(readme_spec, dict) else readme_spec
    readme = (ROOT / "bindings/python" / readme_rel).read_text(encoding="utf-8")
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
    # The extension uses PyO3 abi3-py310. Requires-Python independently
    # enforces the version needed by the Python code bundled with it.
    suffix = f"cp310-abi3-{tag}" if accelerated else f"py3-none-{tag}"
    library = "_accelerated.abi3.so" if accelerated else LIB
    dist_name = re.sub(r"[-_.]+", "_", pyproject["project"].get("name", "tocolo")).lower()
    stem = f"{dist_name}-{VERSION}"
    dist_info = f"{stem}.dist-info"
    metadata_text = wheel_metadata(pyproject, readme)
    files = {
        "tocolo/__init__.py": (
            ROOT / "bindings/python/tocolo/__init__.py"
        ).read_bytes(),
        "tocolo/cache.py": (
            ROOT / "bindings/python/tocolo/cache.py"
        ).read_bytes(),
        "tocolo/_abi.py": (ROOT / "bindings/python/tocolo/_abi.py").read_bytes(),
        "tocolo/types.py": (ROOT / "bindings/python/tocolo/types.py").read_bytes(),
        "tocolo/py.typed": b"",
        "tocolo/__init__.pyi": (
            ROOT / "bindings/python/tocolo/__init__.pyi"
        ).read_bytes(),
        f"tocolo/{library}": native.read_bytes(),
        f"{dist_info}/licenses/LICENSE": (ROOT / "LICENSE").read_bytes(),
        f"{dist_info}/licenses/THIRD_PARTY.txt": notices,
        f"{dist_info}/METADATA": metadata_text.encode("utf-8"),
        f"{dist_info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: tocolo\nRoot-Is-Purelib: false\nTag: {suffix}\n".encode(),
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
    directory.mkdir(exist_ok=True)
    path = directory / f"{stem}-{suffix}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            mode = 0o755 if name == f"tocolo/{library}" else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(info, data)
    # Upgrading a checkout or switching interpreters can change the default
    # tag. Keep the superseded wheel out of dist/*.whl and preserve its bytes.
    if directory == DIST:
        other = "py3-none" if accelerated else "cp310-abi3"
        stale = directory / f"{stem}-{other}-{tag}.whl"
        if stale.is_file():
            history = ROOT / "target/superseded"
            history.mkdir(parents=True, exist_ok=True)
            stale.replace(history / stale.name)
    print(path)


def pack_npm(stage, files, archive_name):
    """Check the final npm pack list before moving a tarball to dist/."""
    npm = shutil.which("npm")
    if not npm:
        raise RuntimeError("npm is required to pack JavaScript distributions")
    (result,) = json.loads(
        subprocess.check_output([npm, "pack", "--ignore-scripts", "--json"], cwd=stage)
    )
    expected = {"package.json", "LICENSE", "README.md", "THIRD_PARTY.txt", *files}
    actual = {entry["path"] for entry in result["files"]}
    if actual != expected:
        raise ValueError(f"unexpected npm file list: {sorted(actual ^ expected)}")
    path = DIST / archive_name
    shutil.move(stage / result["filename"], path)
    print(path)


# Registry-layout rehearsal only. Keep these packages private until a
# registry owner has been selected and each target has passed a native run.
NODE_PLATFORMS = (("darwin", "arm64"), ("linux", "x64"), ("linux", "arm64"), ("win32", "x64"))


def native_name(host, arch):
    return f"@tocolo-local/native-{host}-{arch}" + ("-gnu" if host == "linux" else "")


def _normalize_modes(root, executables=()):
    if sys.platform == "win32":
        return
    exec_set = set(executables)
    for staged_file in root.rglob("*"):
        if staged_file.is_file():
            os.chmod(staged_file, 0o755 if staged_file in exec_set else 0o644)


def _write_zip_member(archive, name, data, *, executable=False):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    mode = 0o755 if executable else 0o644
    info.external_attr = (stat.S_IFREG | mode) << 16
    archive.writestr(info, data)


def node(native, notices, *, split=False):
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        src = ROOT / "bindings/node"
        files = ("index.js", "index.d.ts", "abi.js", "cache.js", "cache.d.ts")
        for f in files:
            shutil.copy(src / f, stage / f)
        package = json.loads((src / "package.json").read_text(encoding="utf-8"))
        if package["version"] != VERSION:
            raise ValueError("Package version mismatch")
        cargo_pkg = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))[
            "package"
        ]
        if "repository" not in package and cargo_pkg.get("repository"):
            package["repository"] = {"type": "git", "url": cargo_pkg["repository"]}
        if "homepage" not in package and cargo_pkg.get("homepage"):
            package["homepage"] = cargo_pkg["homepage"]
        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("node is required to pack tocolo-native but was not found in PATH")
        host, arch = json.loads(
            subprocess.check_output(
                [node_bin, "-p", "JSON.stringify([process.platform,process.arch])"]
            ).decode("utf-8")
        )
        if split:
            if (host, arch) not in NODE_PLATFORMS:
                raise ValueError(f"No platform package for {host}-{arch}")
            (DIST / "npm").mkdir(exist_ok=True)
            package.update(private=True, optionalDependencies={
                native_name(*platform): VERSION for platform in NODE_PLATFORMS
            })
            package["files"].remove("native/**")
        else:
            package.update(os=[host], cpu=[arch])
        (stage / "package.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
        shutil.copy(src / "README.md", stage / "README.md")
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        (stage / "THIRD_PARTY.txt").write_bytes(notices)
        if split:
            # Keep the loader identical on all hosts. Native notices travel
            # in the platform package containing that particular build.
            shutil.copy(ROOT / "NOTICE", stage / "THIRD_PARTY.txt")
            _normalize_modes(stage)
            pack_npm(stage, files, f"npm/tocolo-native-{VERSION}.tgz")
            with tempfile.TemporaryDirectory() as temp:
                platform_stage = Path(temp)
                name = native_name(host, arch)
                meta = dict(name=name, version=VERSION, license="MIT", private=True,
                            os=[host], cpu=[arch], files=[LIB, "THIRD_PARTY.txt"])
                if host == "linux":
                    meta["libc"] = ["glibc"]
                (platform_stage / "package.json").write_text(json.dumps(meta), encoding="utf-8")
                (platform_stage / "README.md").write_text(
                    "Platform library for tocolo-native. Install the matching loader.\n", encoding="utf-8"
                )
                shutil.copy(ROOT / "LICENSE", platform_stage)
                (platform_stage / "THIRD_PARTY.txt").write_bytes(notices)
                dest_lib = platform_stage / LIB
                shutil.copy2(native, dest_lib)
                _normalize_modes(platform_stage, executables=(dest_lib,))
                pack_npm(platform_stage, [LIB], f"npm/{name.split('/')[1]}-{VERSION}.tgz")
            return
        (stage / "native").mkdir()
        dest_lib = stage / "native" / LIB
        shutil.copy2(native, dest_lib)
        _normalize_modes(stage, executables=(dest_lib,))
        pack_npm(stage, (*files, f"native/{LIB}"), f"tocolo-native-{VERSION}-{host}-{arch}.tgz")


def supports_accelerator():
    # Standard CPython's limited API is incompatible with free-threaded
    # interpreters. Windows still uses the independent, tested C library.
    return (
        sys.platform in ("darwin", "linux")
        and sys.implementation.name == "cpython"
        and not sysconfig.get_config_var("Py_GIL_DISABLED")
    )


def standalone(native, packaged, notices, env):
    """One developer kit per host. Only include the files from this build."""
    arch = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(arch, arch)
    cli = native.with_name("tocolo.exe" if sys.platform == "win32" else "tocolo")
    check_build_paths(cli, env)
    members = {
        cli.name: (cli.read_bytes(), True),
        packaged.name: (packaged.read_bytes(), True),
        "tocolo.h": (ROOT / "bindings/include/tocolo.h").read_bytes(),
        "tocolo.hpp": (ROOT / "bindings/cpp/tocolo.hpp").read_bytes(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "THIRD_PARTY.txt": notices,
    }
    if sys.platform == "win32":
        members["tocolo.dll.lib"] = native.with_suffix(".dll.lib").read_bytes()
    path = DIST / f"tocolo-tools-{VERSION}-{sys.platform}-{arch}.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, entry in sorted(members.items()):
            data, executable = entry if isinstance(entry, tuple) else (entry, False)
            _write_zip_member(archive, name, data, executable=executable)
    print(path)


def build(only, prebuilt=None, *, accelerated=False, directory=DIST):
    build_env = os.environ.copy()
    build_args = ["--features", "cli,ffi,parallel" if only == "standalone" else "ffi,parallel"]
    library = LIB
    link_args = []
    if accelerated:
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
    if prebuilt is None:
        subprocess.run(
            [
                *package_cargo(build_env),
                "rustc" if accelerated else "build",
                "--locked",
                "--release",
                *build_args,
                "--lib",
                *(["--bin", "tocolo"] if only == "standalone" else []),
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
        prebuilt.resolve()
        if prebuilt is not None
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
        if prebuilt is None:
            check_build_paths(packaged, build_env)
        if only == "standalone":
            standalone(native, packaged, notices, build_env)
        if only == "library":
            directory = DIST / "native"
            directory.mkdir(exist_ok=True)
            shutil.copy2(packaged, directory / LIB)
            shutil.copyfile(ROOT / "bindings/include/tocolo.h", directory / "tocolo.h")
            shutil.copyfile(ROOT / "LICENSE", directory / "LICENSE")
            (directory / "THIRD_PARTY.txt").write_bytes(notices)
            if sys.platform == "win32" and native.with_suffix(".dll.lib").is_file():
                shutil.copy2(native.with_suffix(".dll.lib"), directory / "tocolo.dll.lib")
            print(directory / LIB)
        if only in ("wheel", "both"):
            wheel(packaged, notices, accelerated=accelerated, directory=directory)
        if only in ("node", "both", "npm"):
            node(packaged, notices, split=only == "npm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=["wheel", "node", "both", "library", "standalone", "npm", "accelerator", "ctypes"], default="both",
        help="standalone builds the CLI and C/C++ kit. npm builds private split packages. "
             "wheel selects PyO3 when supported. both also builds Node and a ctypes wheel. "
             "ctypes and accelerator force a variant in a separate subdirectory.",
    )
    parser.add_argument(
        "--prebuilt-lib", type=Path,
        help="Package an existing C library. Python wheels built from it always use ctypes.",
    )
    opts = parser.parse_args()
    if opts.only == "standalone" and opts.prebuilt_lib:
        parser.error("standalone builds the CLI and the library from the same source")
    preferred = supports_accelerator() and opts.prebuilt_lib is None
    if opts.only == "accelerator":
        if not preferred:
            parser.error("accelerator requires a standard CPython build on macOS or Linux without --prebuilt-lib")
        build("wheel", accelerated=True, directory=DIST / "accelerated")
    elif opts.only == "ctypes":
        build("wheel", opts.prebuilt_lib, directory=DIST / "ctypes")
    elif preferred and opts.only in ("wheel", "both"):
        if opts.only == "both":
            # Only the standalone image can also serve non-Python clients.
            build("both", directory=DIST / "ctypes")
        build("wheel", accelerated=True)
    else:
        build(opts.only, opts.prebuilt_lib)


if __name__ == "__main__":
    main()
