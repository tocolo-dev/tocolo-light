"""Verify the version and assemble tested producer directories without uploading."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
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
        "dist-manylinux-x86_64": {f"{base}-linux_x86_64.zip", *wheels("manylinux_2_28_x86_64")},
        "dist-manylinux-aarch64": {f"{base}-linux_aarch64.zip", *wheels("manylinux_2_28_aarch64")},
    }


def check_directory(directory, expected):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Expected a directory at {directory}")
    names = {path.name for path in directory.iterdir()}
    if names != set(expected):
        raise ValueError(f"Unexpected or missing entries in {directory}: {sorted(names ^ set(expected))}")


RECEIPT = "producer.json"


def candidate_revision():
    # A hosted release always checks out the triggering revision. Also allow
    # a reviewer with that checkout to verify downloaded artifacts offline.
    sha = os.environ.get("GITHUB_SHA") or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Expected a full candidate commit SHA")
    return sha


def digest(path):
    with path.open("rb") as raw:
        return hashlib.file_digest(raw, "sha256").hexdigest()


def inspect_files(directory, producer, expected, revision):
    hashes = {}
    for name in sorted(expected):
        path = directory / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Empty or invalid release file {path}")
        if name in ("LICENSE", "NOTICE") and path.read_bytes() != (ROOT / name).read_bytes():
            raise ValueError(f"Stale notice {path}")
        hashes[name] = digest(path)
    record = {"commit": revision, "producer": producer, "version": VERSION, "sha256": hashes}
    return hashes, (json.dumps(record, sort_keys=True, indent=2) + "\n").encode("ascii")


def record(producer, directory):
    expected = inventory()[producer]
    check_directory(directory, expected)
    _, receipt = inspect_files(directory, producer, expected, candidate_revision())
    with (directory / RECEIPT).open("xb") as out:
        out.write(receipt)


def assemble(source, output):
    groups = inventory()
    revision = candidate_revision()
    check_directory(source, groups)
    files = {}
    for producer, expected in groups.items():
        directory = source / producer
        check_directory(directory, expected | {RECEIPT})
        hashes, receipt = inspect_files(directory, producer, expected, revision)
        path = directory / RECEIPT
        if path.is_symlink() or not path.is_file() or path.read_bytes() != receipt:
            raise ValueError(f"Changed bytes or wrong candidate in {producer}")
        for name, sha in hashes.items():
            if name in files:
                raise ValueError(f"Duplicate release file {name}")
            files[name] = (directory / name, sha)

    output.mkdir()
    lines = []
    for name, (path, expected_hash) in sorted(files.items()):
        target = output / name
        shutil.copyfile(path, target)
        if digest(target) != expected_hash:
            raise ValueError(f"File changed while staging {name}")
        lines.append(f"{expected_hash}  {name}\n")
    (output / "SHA256SUMS.txt").write_bytes("".join(lines).encode("ascii"))
    print(f"Verified {len(files)} assets from {len(groups)} producers for {revision}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--record", nargs=2, metavar=("PRODUCER", "DIRECTORY"))
    actions.add_argument("--assemble", nargs=2, type=Path, metavar=("SOURCE", "OUTPUT"))
    args = parser.parse_args()
    check_version(os.environ["GITHUB_REF_NAME"] if os.environ.get("GITHUB_REF_TYPE") == "tag" else None)
    print(f"Package versions agree on {VERSION}")
    if args.record:
        producer, directory = args.record
        if producer not in inventory():
            parser.error(f"Unknown producer {producer}")
        record(producer, Path(directory))
    elif args.assemble:
        assemble(*args.assemble)
