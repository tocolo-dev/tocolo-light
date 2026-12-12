#!/usr/bin/env python3
"""Bind the publish job to the crate, WASM and managed archives tested by its build job."""

import argparse
import json
import os
import sys
import tarfile
import tomllib
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from common import require, sha
from native_install import revision
from release_identity import version


def check_managed(path, release):
    """Check only local producer outputs. Downloaded files are compared by hash."""
    with zipfile.ZipFile(path) as archive:
        if path.suffix == ".nupkg":
            package = ET.fromstring(archive.read("Lexcount.nuspec"))
            require(
                package.findtext("{*}metadata/{*}id") == "Lexcount"
                and package.findtext("{*}metadata/{*}version") == release
                and "lib/net10.0/Lexcount.Managed.dll" in archive.namelist(),
                "NuGet package identity mismatch",
            )
            return

        manifest = archive.read("META-INF/MANIFEST.MF").decode().splitlines()
        require(
            f"Implementation-Version: {release}" in manifest, "JAR version mismatch"
        )
        jna = path.name.startswith("lexcount-jna-")
        sources = path.name.endswith("-sources.jar")
        suffix = ".java" if sources else ".class"
        native = archive.read("io/lexcount/Native" + suffix)
        if sources:
            marker = b"com.sun.jna" if jna else b"java.lang.foreign"
        else:
            marker = b"com/sun/jna" if jna else b"java/lang/foreign"
            expected = 61 if jna else 66  # Java 17 and 22, respectively.
            require(
                all(
                    archive.read(name)[:8]
                    == bytes.fromhex("cafebabe0000") + expected.to_bytes(2, "big")
                    for name in archive.namelist()
                    if name.endswith(".class")
                ),
                "JAR class version mismatch",
            )
        require(marker in native, "wrong JVM adapter")


def receipt(directory, release, commit, *, inspect=True):
    """Check embedded package identities as well as filenames. Extract nothing to disk."""
    crate = f"lexcount-{release}"
    wasm = ("lexcount-wasm", "lexcount-wasm-slim")
    expected = {crate + ".crate", *(f"{pkg}-{release}.tgz" for pkg in wasm)}
    expected.add(f"Lexcount.{release}.nupkg")
    for artifact in ("lexcount", "lexcount-jna"):
        expected.update(
            (f"{artifact}-{release}.jar", f"{artifact}-{release}-sources.jar")
        )
    archives = {
        p.name: p
        for p in directory.iterdir()
        if p.suffix in {".crate", ".jar", ".nupkg"}
        or (p.suffix == ".tgz" and not p.name.startswith("lexcount-native-"))
    }
    require(
        archives.keys() == expected,
        f"unexpected archive set: {archives.keys() ^ expected}",
    )
    hashes = {}
    for name, path in sorted(archives.items()):
        require(path.is_file() and not path.is_symlink(), f"invalid archive: {name}")
        hashes[name] = sha(path)
        if not inspect:
            continue
        if path.suffix in {".jar", ".nupkg"}:
            check_managed(path, release)
            continue
        with tarfile.open(path, "r:gz") as archive:
            if path.suffix == ".crate":
                package = tomllib.load(archive.extractfile(f"{crate}/Cargo.toml"))[
                    "package"
                ]
                vcs = json.load(archive.extractfile(f"{crate}/.cargo_vcs_info.json"))
                require(vcs["git"] == {"sha1": commit}, f"stale or dirty crate: {name}")
                expected_name = "lexcount"
            else:
                package = json.load(archive.extractfile("package/package.json"))
                expected_name = name.removesuffix(f"-{release}.tgz")
            require(
                package["name"] == expected_name and package["version"] == release,
                f"package identity mismatch: {name}",
            )
    return {"revision": commit, "version": release, "sha256": hashes}


def verify(directory, release, commit, tested, rebuilt=None):
    # The builder checked metadata before testing. Compare bytes without
    # parsing downloaded archives in the credential-bearing job.
    current = receipt(directory, release, commit, inspect=False)
    require(current == tested, "portable archives differ from tested build")
    if rebuilt:
        name = f"lexcount-{release}.crate"
        require(sha(rebuilt / name) == tested["sha256"][name], "rebuilt crate differs")


def authorize(request, tested):
    """Cargo asks for read access before packaging and supplies cksum on publish."""
    registry = request["registry"]
    require(
        request["v"] == 1
        and request["kind"] == "get"
        and registry.get("name") in (None, "crates-io")
        and registry["index-url"]
        in (
            "https://github.com/rust-lang/crates.io-index",
            "sparse+https://index.crates.io/",
        ),
        "unexpected Cargo registry or operation",
    )
    if request["operation"] == "read":
        return "public-index"
    release = tested["version"]
    require(
        request["operation"] == "publish"
        and request["name"] == "lexcount"
        and request["vers"] == release
        and request["cksum"] == tested["sha256"][f"lexcount-{release}.crate"],
        "refusing to publish an untested crate",
    )
    token = os.environ["LEXCOUNT_PUBLISH_TOKEN"]
    require(token, "missing crates.io token")
    return token


def cargo_plugin():
    # Cargo's credential protocol supplies one JSON object per line on stdin.
    # Never cache the preflight reply or print any request or environment data.
    print('{"v":[1]}', flush=True)
    for line in sys.stdin:
        try:
            tested = json.loads(os.environ["LEXCOUNT_PORTABLE_RECEIPT"])
            token = authorize(json.loads(line), tested)
        except (AssertionError, KeyError, ValueError, TypeError):
            print(
                '{"Err":{"kind":"other","message":"release identity check failed"}}',
                flush=True,
            )
            return
        result = {
            "kind": "get",
            "token": token,
            "cache": "never",
            "operation_independent": False,
        }
        print(json.dumps({"Ok": result}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--rebuilt", type=Path)
    args = parser.parse_args()
    release = version()
    if args.record:
        require(not args.rebuilt, "use --rebuilt with --verify")
        print(json.dumps(receipt(args.record, release, revision()), sort_keys=True))
    else:
        tested = json.loads(os.environ["LEXCOUNT_PORTABLE_RECEIPT"])
        verify(args.verify, release, revision(), tested, args.rebuilt)
        print(f"Verified crate, WASM, JVM and NuGet archives for {release}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--cargo-plugin"]:
        cargo_plugin()
    else:
        main()
