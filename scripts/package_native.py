"""Build host-native Python and Node archives into dist/. Requires Rust, Python 3.11+ and npm."""

import argparse
import base64
import csv
import hashlib
import io
import json
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
LIB = {"win32": "lexcount.dll", "darwin": "liblexcount.dylib"}.get(
    sys.platform, "liblexcount.so"
)


def licenses(metadata):
    parts = [
        (ROOT / "NOTICE").read_text(encoding="utf-8"),
        (ROOT / "LICENSE").read_text(encoding="utf-8"),
    ]
    for path in sorted((ROOT / "docs/licenses").glob("*.txt")):
        parts.extend([path.name, path.read_text(encoding="utf-8")])
    active = {n["id"] for n in metadata["resolve"]["nodes"]}
    for p in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
        if p["id"] not in active or p["source"] is None:
            continue
        directory = Path(p["manifest_path"]).parent
        parts.append(
            f"{p['name']} {p['version']}  |  {p['license']}  |  {p['repository']}"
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
                parts.extend([str(file.relative_to(directory)), file.read_text(encoding="utf-8")])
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


def wheel(native, notices):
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
        minimum = re.search(r"\bminos (\d+)\.(\d+)", load_commands)
        if minimum is None:
            raise RuntimeError("Missing Mach-O deployment target")
        tag = f"macosx_{minimum[1]}_{minimum[2]}_{platform.machine()}"
    suffix = f"py3-none-{tag}"
    stem = f"lexcount_native-{VERSION}"
    dist_info = f"{stem}.dist-info"
    keywords = ",".join(pyproject["project"].get("keywords", []))
    classifiers = "".join(
        f"Classifier: {c}\n" for c in pyproject["project"].get("classifiers", [])
    )
    metadata_headers = (
        f"Metadata-Version: 2.4\n"
        f"Name: lexcount-native\n"
        f"Version: {VERSION}\n"
        f"Requires-Python: {pyproject['project'].get('requires-python', '>=3.10')}\n"
        f"License-Expression: MIT\n"
        f"License-File: LICENSE\n"
        f"License-File: THIRD_PARTY.txt\n"
        f"Summary: {pyproject['project'].get('description', 'In-process Rust token counting, budgeting, profiling, and cost estimation')}\n"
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
        "lexcount/py.typed": b"",
        "lexcount/__init__.pyi": (
            ROOT / "bindings/python/lexcount/__init__.pyi"
        ).read_bytes(),
        f"lexcount/{LIB}": native.read_bytes(),
        f"{dist_info}/licenses/LICENSE": (ROOT / "LICENSE").read_bytes(),
        f"{dist_info}/licenses/THIRD_PARTY.txt": notices,
        f"{dist_info}/METADATA": (metadata_headers + readme).encode("utf-8"),
        f"{dist_info}/WHEEL": f"Wheel-Version: 1.0\nGenerator: lexcount\nRoot-Is-Purelib: false\nTag: {suffix}\n".encode(),
    }
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, data in files.items():
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        )
        writer.writerow((name, "sha256=" + digest, len(data)))
    writer.writerow((f"{dist_info}/RECORD", "", ""))
    files[f"{dist_info}/RECORD"] = record.getvalue().encode()
    path = DIST / f"{stem}-{suffix}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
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
        host, arch = json.loads(
            subprocess.check_output(
                ["node", "-p", "JSON.stringify([process.platform,process.arch])"]
            )
        )
        package.update(os=[host], cpu=[arch])
        (stage / "package.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
        shutil.copy(ROOT / "README.md", stage / "README.md")
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        (stage / "THIRD_PARTY.txt").write_bytes(notices)
        (stage / "native").mkdir()
        shutil.copy(native, stage / "native" / LIB)
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required to pack lexcount-native but was not found in PATH")
        name = json.loads(
            subprocess.check_output(
                [npm, "pack", "--json", "--pack-destination", str(stage)], cwd=stage
            )
        )[0]["filename"]
        path = DIST / f"lexcount-native-{VERSION}-{host}-{arch}.tgz"
        shutil.move(stage / name, path)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["wheel", "node", "both"], default="both")
    options = parser.parse_args()
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--features",
            "ffi,parallel",
            "--lib",
        ],
        cwd=ROOT,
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
                "--features",
                "ffi,parallel",
                "--format-version",
                "1",
                "--filter-platform",
                host,
            ],
            cwd=ROOT,
        )
    )
    native = Path(metadata["target_directory"]) / "release" / LIB
    DIST.mkdir(exist_ok=True)
    notices = licenses(metadata)
    with tempfile.TemporaryDirectory() as tmp:
        packaged = Path(tmp) / LIB
        shutil.copyfile(native, packaged)
        if sys.platform == "darwin":
            subprocess.run(
                ["install_name_tool", "-id", "@rpath/" + LIB, packaged], check=True
            )
            subprocess.run(["codesign", "--force", "--sign", "-", packaged], check=True)
        if options.only in ("wheel", "both"):
            wheel(packaged, notices)
        if options.only in ("node", "both"):
            node(packaged, notices)
