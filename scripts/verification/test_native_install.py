"""Offline negative controls for the release archive checks."""

from pathlib import Path
import tempfile
import unittest

from common import read, sha, write
from native_install import verify


class NativeReceipts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for os, arch, wheel in [
            ("darwin", "arm64", "macosx_11_0_arm64"),
            ("win32", "x64", "win_amd64"),
            ("linux", "x64", "manylinux_2_28_x86_64"),
        ]:
            for runtime, name in [
                ("python", f"lexcount-2.0.0-py3-none-{wheel}.whl"),
                ("node", f"lexcount-native-2.0.0-{os}-{arch}.tgz"),
            ]:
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
