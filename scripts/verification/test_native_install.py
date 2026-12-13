"""Offline negative controls for the release archive checks."""

from pathlib import Path
import tempfile
import unittest

from common import read, sha, write
from native_install import verify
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
            ("linux", "arm64", None),
        ]:
            distributions = [("tools", f"tocolo-tools-{tag}-{os}-{arch}.zip")]
            if os == "darwin":
                distributions.append(("ruby", f"tocolo-{tag}.gem"))
            if wheel:
                distributions.extend([
                    ("python", f"tocolo_native-{tag}-py3-none-{wheel}.whl"),
                    ("node", f"tocolo-native-{tag}-{os}-{arch}.tgz"),
                ])
                if os != "win32":
                    distributions.append(
                        ("python-abi3", f"tocolo_native-{tag}-cp310-abi3-{wheel}.whl")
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
