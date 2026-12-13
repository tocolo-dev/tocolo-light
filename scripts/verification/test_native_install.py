"""Offline negative controls for the release archive checks."""

import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
import zipfile

from common import ROOT, read, sha, write
from native_install import unpack_tools, verify
from release_identity import version


class NativeReceipts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        tag = version()
        for os, arch, wheel in [
            ("darwin", "arm64", "macosx_11_0_arm64"),
            ("win32", "x64", "win_amd64"),
            ("linux", "x64", "manylinux_2_28_x86_64"),
            ("linux", "arm64", "manylinux_2_28_aarch64"),
        ]:
            distributions = [
                ("tools", f"tocolo-tools-{tag}-{os}-{arch}.zip"),
                ("python", f"tocolo-{tag}-py3-none-{wheel}.whl"),
                ("node", f"tocolo-native-{tag}-{os}-{arch}.tgz"),
            ]
            if os == "darwin":
                distributions.append(("ruby", f"tocolo-{tag}.gem"))
            if os != "win32":
                distributions.append(
                    ("python-abi3", f"tocolo-{tag}-cp310-abi3-{wheel}.whl")
                )
            for runtime, name in distributions:
                archive = self.root / name
                archive.write_bytes(name.encode())
                write(
                    self.root / (name + ".install.json"),
                    dict(
                        archive=name,
                        sha256=sha(archive),
                        revision="fixture",
                        os=os,
                        arch=arch,
                        runtime=runtime,
                        version="test",
                        status="passed",
                    ),
                )

    def test_complete(self):
        verify(self.root, "fixture")

    def test_missing_python_flavor(self):
        next(self.root.glob("*abi3*macosx*.whl")).unlink()
        with self.assertRaisesRegex(AssertionError, "missing native installs"):
            verify(self.root, "fixture")

    def test_receipt_for_wrong_wheel_flavor(self):
        path = next(self.root.glob("*abi3*.install.json"))
        write(path, dict(read(path), runtime="python"))
        with self.assertRaisesRegex(AssertionError, "unexpected or duplicate"):
            verify(self.root, "fixture")

    def test_wrong_distribution_name_or_version(self):
        archive = next(self.root.glob("*abi3*macosx*.whl"))
        old_name = archive.name
        new_name = "other-1.2.3-cp310-abi3-macosx_11_0_arm64.whl"
        archive.rename(self.root / new_name)
        receipt = read(self.root / (old_name + ".install.json"))
        write(self.root / (new_name + ".install.json"), dict(receipt, archive=new_name))
        with self.assertRaisesRegex(AssertionError, "unexpected or duplicate"):
            verify(self.root, "fixture")

    def test_missing_arm_kit(self):
        next(self.root.glob("*linux-arm64.zip")).unlink()
        with self.assertRaisesRegex(AssertionError, "missing native installs"):
            verify(self.root, "fixture")

    def test_missing_arm64_wheel(self):
        next(self.root.glob("*abi3*aarch64*.whl")).unlink()
        with self.assertRaisesRegex(AssertionError, "missing native installs"):
            verify(self.root, "fixture")

    def test_missing_arm64_node(self):
        next(self.root.glob("*linux-arm64.tgz")).unlink()
        with self.assertRaisesRegex(AssertionError, "missing native installs"):
            verify(self.root, "fixture")

    def test_changed_gem(self):
        next(self.root.glob("*.gem")).write_bytes(b"changed")
        with self.assertRaisesRegex(AssertionError, "artifact mismatch"):
            verify(self.root, "fixture")

    def test_missing_target(self):
        next(self.root.glob("*win32*.tgz")).unlink()
        with self.assertRaisesRegex(AssertionError, "missing native installs"):
            verify(self.root, "fixture")

    def test_changed_archive(self):
        next(self.root.glob("*manylinux*.whl")).write_bytes(b"replaced")
        with self.assertRaisesRegex(AssertionError, "artifact mismatch"):
            verify(self.root, "fixture")

    def test_wrong_host(self):
        path = next(self.root.glob("*darwin*.install.json"))
        write(path, dict(read(path), arch="x64"))
        with self.assertRaisesRegex(AssertionError, "unexpected or duplicate"):
            verify(self.root, "fixture")

    def test_wrong_commit(self):
        with self.assertRaisesRegex(AssertionError, "stale or failed"):
            verify(self.root, "new-revision")

    def test_kit_permissions(self):
        exe = "tocolo.exe" if os.name == "nt" else "tocolo"
        lib = {"darwin": "libtocolo.dylib", "win32": "tocolo.dll"}.get(
            sys.platform, "libtocolo.so"
        )
        members = {
            exe: (b"cli", 0o755),
            lib: (b"lib", 0o755),
            "tocolo.h": ((ROOT / "bindings/include/tocolo.h").read_bytes(), 0o644),
            "tocolo.hpp": ((ROOT / "bindings/cpp/tocolo.hpp").read_bytes(), 0o644),
            "LICENSE": (b"MIT", 0o644),
            "THIRD_PARTY.txt": (b"notices", 0o644),
        }
        if os.name == "nt":
            members["tocolo.dll.lib"] = (b"import", 0o644)

        def write_kit(path, overrides=()):
            bad = dict(overrides)
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as kit:
                for name, (data, mode) in sorted(members.items()):
                    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.create_system = 3
                    info.external_attr = bad.get(name, (stat.S_IFREG | mode) << 16)
                    kit.writestr(info, data)

        good = self.root / "good.zip"
        write_kit(good)
        out = self.root / "good-out"
        out.mkdir()
        cli, shared = unpack_tools(good, out)
        self.assertEqual(cli.name, exe)
        self.assertEqual(shared.name, lib)

        private_notices = self.root / "bad.zip"
        write_kit(private_notices, overrides={"THIRD_PARTY.txt": 0o600 << 16})
        bad_out = self.root / "bad-out"
        bad_out.mkdir()
        with self.assertRaisesRegex(AssertionError, "unexpected kit permissions"):
            unpack_tools(private_notices, bad_out)
