"""Verify the version and assemble the seven producer directories without uploading."""

import argparse
import hashlib
import json
import os
import re
import shutil
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from package import ROOT, VERSION


def check_version(tag=None):
    def binding(path):
        return (ROOT / "bindings" / path).read_text(encoding="utf-8")

    if not re.fullmatch(r"\d+\.\d+\.\d+", VERSION):
        raise ValueError("Expected a three-part release version")
    if tag is not None and tag != "v" + VERSION:
        raise ValueError(f"Tag must be v{VERSION}")
    versions = {
        "native": tomllib.loads(binding("native/Cargo.toml"))["package"]["version"],
        "npm": json.loads(binding("js/package.json"))["version"],
        "Python": re.findall(r'^__version__ = "([^"]+)"$', binding("python/tocolo_light/__init__.py"), re.M),
        "Ruby": re.findall(r'^  spec\.version = "([^"]+)"$', binding("ruby/tocolo-light.gemspec"), re.M),
        "JVM": ET.fromstring(binding("jvm/pom.xml")).findtext("{*}version"),
        ".NET": ET.fromstring(binding("dotnet/Tocolo.Light.csproj")).findtext("PropertyGroup/Version"),
    }
    for name, value in versions.items():
        if value != ([VERSION] if isinstance(value, list) else VERSION):
            raise ValueError(f"Expected {name} version {VERSION}, found {value!r}")


def inventory():
    base = f"tocolo-light-{VERSION}"

    def wheels(tag):
        return {f"tocolo_light-{VERSION}-{abi}-{tag}.whl" for abi in ("py3-none", "cp310-abi3")}

    return {
        "dist-web-crate": {
            f"{base}.crate", f"{base}.tgz", f"{base}.wasm",
            f"tocolo-light-universal-{VERSION}.wasm", "tocolo-light.html", "LICENSE", "NOTICE",
        },
        "dist-macos-arm64": {f"{base}-macosx_11_0_arm64.zip", *wheels("macosx_11_0_arm64")},
        "dist-windows-x64": {f"{base}-win_amd64.zip", *wheels("win_amd64")},
        "dist-linux-x64-native": {f"{base}-linux_x86_64.zip"},
        "dist-linux-arm64-native": {f"{base}-linux_aarch64.zip"},
        "dist-manylinux-x86_64": wheels("manylinux_2_28_x86_64"),
        "dist-manylinux-aarch64": wheels("manylinux_2_28_aarch64"),
    }


def check_directory(directory, expected):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a directory at {directory}")
    names = {path.name for path in directory.iterdir()}
    if names != set(expected):
        raise ValueError(f"Unexpected or missing entries in {directory}: {sorted(names ^ set(expected))}")


def assemble(source, output):
    groups = inventory()
    check_directory(source, groups)
    files = {}
    for producer, expected in groups.items():
        check_directory(source / producer, expected)
        for name in expected:
            path = source / producer / name
            if name in files or path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Duplicate, empty or invalid release file {path}")
            if name in ("LICENSE", "NOTICE") and path.read_bytes() != (ROOT / name).read_bytes():
                raise ValueError(f"Stale notice {path}")
            files[name] = path

    output.mkdir()
    lines = []
    for name, path in sorted(files.items()):
        target = output / name
        shutil.copyfile(path, target)
        with target.open("rb") as raw:
            digest = hashlib.file_digest(raw, "sha256").hexdigest()
        lines.append(f"{digest}  {name}\n")
    (output / "SHA256SUMS.txt").write_bytes("".join(lines).encode("ascii"))
    print(f"Verified {len(files)} assets from {len(groups)} producers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assemble", nargs=2, type=Path, metavar=("SOURCE", "OUTPUT"))
    args = parser.parse_args()
    check_version(os.environ["GITHUB_REF_NAME"] if os.environ.get("GITHUB_REF_TYPE") == "tag" else None)
    print(f"Package versions agree on {VERSION}")
    if args.assemble:
        assemble(*args.assemble)
