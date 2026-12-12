"""Check versioned packages against a single source tree, without registry access."""

import argparse
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from common import ROOT, read, require


def check_shared_dependencies(root, extension):
    """Keep the same locked implementations of shared crates across both wheels."""

    def key(p):
        return p["name"], p["version"], p.get("source"), p.get("checksum")

    names = {p["name"] for p in root}
    pinned = {key(p) for p in root}
    for p in extension:
        if p["name"] in names:
            require(key(p) in pinned, f"accelerator dependency drift: {p['name']}")


def version():
    def manifest(path):
        return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))

    cargo = manifest("Cargo.toml")["package"]["version"]
    node = read(ROOT / "bindings/node/package.json")
    lock = read(ROOT / "bindings/node/package-lock.json")
    for key in ("dependencies", "engines"):
        require(
            node[key] == lock["packages"][""].get(key),
            f"bindings/node/package-lock.json {key} do not match package.json",
        )
    gem = (ROOT / "bindings/ruby/lexcount.gemspec").read_text()
    nuget = ET.parse(ROOT / "bindings/dotnet/Lexcount/Lexcount.csproj")
    versions = {
        "python": manifest("bindings/python/pyproject.toml")["project"]["version"],
        "node": node["version"],
        "node lock": lock["version"],
        "node lock root": lock["packages"][""]["version"],
        "ruby": re.search(r'spec\.version\s*=\s*"([^"]+)"', gem)[1],
        "nuget": nuget.findtext("PropertyGroup/Version"),
    }
    accelerator = "bindings/python/accelerator/Cargo.lock"
    check_shared_dependencies(
        manifest("Cargo.lock")["package"], manifest(accelerator)["package"]
    )
    for path in ("Cargo.lock", "verification/kani/Cargo.lock", accelerator):
        (versions[path],) = [
            p["version"] for p in manifest(path)["package"] if p["name"] == "lexcount"
        ]
    for name, package in versions.items():
        require(package == cargo, f"{name} is {package}, expected {cargo}")
    major = cargo.split(".")[0]
    header = (ROOT / "bindings/include/lexcount.h").read_text()
    require(
        set(re.findall(r"lexcount_v(\d+)_\w+\(", header)) == {major},
        "C ABI major mismatch",
    )
    module = (ROOT / "bindings/go/go.mod").read_text().splitlines()[0]
    require(module.endswith("/v" + major), "Go module major mismatch")
    return cargo


def archive_for(package, release, directory=ROOT / "dist"):
    """Select one current artifact. Never guess between multiple native builds."""
    tag = re.escape(release)
    patterns = {
        "wheel": rf"lexcount_native-{tag}-(?:cp310-abi3|py3-none)-[^/]+\.whl",
        "lexcount-native": rf"lexcount-native-{tag}-[a-z0-9_]+-[a-z0-9_]+\.tgz",
        "lexcount-wasm": rf"lexcount-wasm-{tag}\.tgz",
        "lexcount-wasm-slim": rf"lexcount-wasm-slim-{tag}\.tgz",
    }
    matches = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and re.fullmatch(patterns[package], p.name)
    )
    require(
        len(matches) == 1,
        f"expected one {package} {release} archive in {directory}, found {[p.name for p in matches]}",
    )
    return matches[0]


def standalone_wheel(wheel):
    """An abi3 extension also exports the C ABI, but requires a running Python."""
    if "-cp310-abi3-" not in wheel.name:
        return wheel
    path = wheel.parent / "ctypes" / wheel.name.replace("-cp310-abi3-", "-py3-none-")
    require(
        path.is_file(), f"missing ctypes wheel {path}. Run scripts/package_native.py"
    )
    return path


def check_tags(release, head, tags, requested=None):
    primary = "v" + release
    if requested:
        require(requested == primary, f"expected {primary}, got {requested}")
    for name in (primary, f"bindings/go/{primary}"):
        if name in tags:
            require(
                tags[name] == head,
                f"{name} belongs to another commit. Choose a fresh version.",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="tag being released")
    parser.add_argument(
        "--candidate", action="store_true", help="reject reused local tags"
    )
    args = parser.parse_args()
    release = version()
    if args.tag or args.candidate:

        def git(*cmd):
            return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

        names = git(
            "tag", "--list", f"v{release}", f"bindings/go/v{release}"
        ).splitlines()
        tags = {tag: git("rev-parse", f"refs/tags/{tag}^{{commit}}") for tag in names}
        check_tags(release, git("rev-parse", "HEAD"), tags, args.tag)
    print(f"Package versions agree on {release}")


if __name__ == "__main__":
    main()
