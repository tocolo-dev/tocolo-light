"""Install native distributions in clean consumers, or check release receipts."""

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile

from common import ROOT, read, require, sha, write
from release_identity import version as release_version


def revision():
    return (
        os.environ.get("GITHUB_SHA")
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    )


def unpack_tools(archive, root):
    """Only extract known files from a local producer, never in the publish job."""
    exe = "tocolo.exe" if os.name == "nt" else "tocolo"
    lib = {"darwin": "libtocolo.dylib", "win32": "tocolo.dll"}.get(sys.platform, "libtocolo.so")
    expected = {exe, lib, "tocolo.h", "tocolo.hpp", "LICENSE", "THIRD_PARTY.txt"}
    if os.name == "nt":
        expected.add("tocolo.dll.lib")
    with zipfile.ZipFile(archive) as kit:
        require(sorted(kit.namelist()) == sorted(expected), "unexpected developer kit contents")
        for name in expected:
            info = kit.getinfo(name)
            require(info.file_size > 0, f"empty kit member {name}")
            expected_mode = stat.S_IFREG | (0o755 if name in (exe, lib) else 0o644)
            require(
                (info.external_attr >> 16) == expected_mode,
                f"unexpected kit permissions for {name}",
            )
            kit.extract(name, root)
    for header in ("include/tocolo.h", "cpp/tocolo.hpp"):
        require(sha(ROOT / "bindings" / header) == sha(root / Path(header).name), "wrong header")
    cli = root / exe
    cli.chmod(0o755)
    return cli, root / lib


def install(archive, out):
    archive = archive.resolve(strict=True)
    env = os.environ.copy()
    for key in (
        "TOCOLO_LIBRARY",
        "TOCOLO_ACCELERATOR",
        "TOCOLO_TEST_CACHE",
        "PYTHONPATH",
        "PYTHONHOME",
        "NODE_PATH",
        "NODE_OPTIONS",
        "GEM_HOME",
        "GEM_PATH",
        "RUBYLIB",
        "RUBYOPT",
    ):
        env.pop(key, None)
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(machine, machine)
    digest = sha(archive)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()

        def run(*args):
            subprocess.run(args, cwd=root, env=env, check=True)

        if archive.suffix in (".zip", ".gem"):
            release = release_version()
            kit = archive if archive.suffix == ".zip" else archive.with_name(
                f"tocolo-tools-{release}-{sys.platform}-{arch}.zip"
            )
            cli, library = unpack_tools(kit, root)
            env["TOCOLO_LIBRARY"] = str(library)
            if archive.suffix == ".zip":
                result = subprocess.check_output(
                    [cli, "-q", "text", "gpt-4o", "hello world"], cwd=root, env=env, text=True
                )
                require(result.strip() == "2", "CLI count mismatch")
                env.update(PYTHONPATH=str(ROOT / "bindings/python"), TOCOLO_ACCELERATOR="0")
                run(sys.executable, ROOT / "tests/native_python.py")
                runtime, version = "tools", release
            else:
                env["GEM_HOME"] = str(root / "gems")
                # Use the runner's Fiddle and install the local binding in isolation.
                run("gem", "install", "--local", "--no-document", "--ignore-dependencies", archive)
                run("ruby", "-rtocolo", "-e",
                    'abort unless Gem.loaded_specs.fetch("tocolo").gem_dir.start_with?(ENV.fetch("GEM_HOME") + "/")')
                run("ruby", ROOT / "tests/native_ruby.rb", "--installed")
                runtime = "ruby"
                version = subprocess.check_output(
                    ["ruby", "-v"], cwd=root, env=env, text=True
                ).strip()
        elif archive.suffix == ".whl":
            run(sys.executable, "-I", "-m", "venv", "venv")
            exe = (
                root
                / "venv"
                / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            )
            run(exe, "-I", "-m", "pip", "install", "--no-index", "--no-deps", archive)
            run(
                exe,
                "-I",
                "-c",
                "import tocolo, pathlib; assert pathlib.Path(tocolo.__file__).resolve().is_relative_to(pathlib.Path.cwd())",
            )
            run(exe, "-I", ROOT / "tests/native_python.py")
            if "-cp310-abi3-" in archive.name:
                run(
                    exe,
                    "-I",
                    "-X",
                    "faulthandler",
                    ROOT / "tests/accelerated_python.py",
                )
                env["TOCOLO_ACCELERATOR"] = "0"
                run(exe, "-I", ROOT / "tests/native_python.py")
                runtime = "python-abi3"
            else:
                run(
                    exe,
                    "-I",
                    "-c",
                    "import tocolo; assert not tocolo.Counter('gpt-4o').accelerated",
                )
                runtime = "python"
            version = platform.python_version()
        else:
            require(
                archive.name.startswith("tocolo-native-") and archive.suffix == ".tgz",
                "expected native npm archive",
            )
            npm = shutil.which("npm")
            require(npm, "npm not found")
            (root / "package.json").write_text('{"private":true}')
            run(
                npm,
                "install",
                "--prefix",
                root,
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                archive,
            )
            run(
                "node",
                "-e",
                """const path = require('node:path');
const relative = path.relative(process.cwd(), require.resolve('tocolo-native'));
require('node:assert/strict')(relative.startsWith('node_modules' + path.sep));""",
            )
            run("node", ROOT / "tests/native_node.mjs")
            runtime = "node"
            version = subprocess.check_output(
                ["node", "-v"], cwd=root, env=env, text=True
            ).strip()
    require(digest == sha(archive), "distribution changed during test")
    write(
        out / (archive.name + ".install.json"),
        dict(
            archive=archive.name,
            sha256=digest,
            revision=revision(),
            os=sys.platform,
            arch=arch,
            runtime=runtime,
            version=version,
            status="passed",
        ),
    )


def verify(directory, commit):
    release = re.escape(release_version())
    targets = {}
    for host, arch, platform_tag in (
        ("darwin", "arm64", r"macosx_\d+_\d+_arm64"),
        ("win32", "x64", "win_amd64"),
        ("linux", "x64", r"manylinux_2_28_x86_64"),
        ("linux", "arm64", None),
    ):
        targets[host, arch, "tools"] = rf"tocolo-tools-{release}-{host}-{arch}\.zip"
        if platform_tag is None:
            continue
        targets[host, arch, "node"] = rf"tocolo-native-{release}-{host}-{arch}\.tgz"
        targets[host, arch, "python"] = (
            rf"tocolo_native-{release}-py3-none-{platform_tag}\.whl"
        )
        if host != "win32":
            targets[host, arch, "python-abi3"] = (
                rf"tocolo_native-{release}-cp310-abi3-{platform_tag}\.whl"
            )
    targets["darwin", "arm64", "ruby"] = rf"tocolo-{release}\.gem"
    files = sorted(p for pattern in ("*.whl", "tocolo-native-*.tgz", "*.zip", "*.gem")
                   for p in directory.glob(pattern))
    for archive in files:
        require(
            archive.is_file() and not archive.is_symlink(), "expected a native file"
        )
        receipt = read(directory / (archive.name + ".install.json"))
        row = receipt["os"], receipt["arch"], receipt["runtime"]
        tag = targets.pop(row, None)
        require(
            tag and re.fullmatch(tag, archive.name),
            f"unexpected or duplicate target {row} for {archive.name}",
        )
        require(
            receipt["archive"] == archive.name and receipt["sha256"] == sha(archive),
            f"artifact mismatch {archive.name}",
        )
        require(
            receipt["status"] == "passed"
            and receipt["version"]
            and receipt["revision"] == commit,
            f"stale or failed receipt {archive.name}",
        )
    require(not targets, f"missing native installs: {sorted(targets)}")
    print("All native distributions match clean-install receipts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "target/installs")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        require(not args.archives, "choose install or verify")
        verify(args.verify, revision())
    else:
        require(args.archives, "supply archives to install")
        for archive in args.archives:
            install(archive, args.out)


if __name__ == "__main__":
    main()
