"""Negative and positive release guard tests. All assets here are local fixtures."""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import package
import release_assets as release
from check_links import RELEASE, check_packaged_links
from test_packages import check_manylinux


class ReleaseTests(unittest.TestCase):
    def test_offline_package_links(self):
        files = {"docs/help.md": b"[license](../LICENSE#terms)", "LICENSE": b"test"}
        check_packaged_links(files, files.__getitem__)
        stale_tag = RELEASE.replace("/blob/v", "/blob/v9") + "lab/README.md"
        for missing in ("../README.md", RELEASE + "no-such-file", stale_tag):
            files["docs/help.md"] = f"[more]({missing})".encode()
            with self.assertRaisesRegex(ValueError, "Broken package link"):
                check_packaged_links(files, files.__getitem__)
        files["docs/help.md"] = f"[source]({RELEASE}lab/README.md)".encode()
        check_packaged_links(files, files.__getitem__)

    def setUp(self):
        revision = patch.dict(os.environ, GITHUB_SHA="a" * 40)
        revision.start()
        self.addCleanup(revision.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "checked"
        self.source = self.root / "inputs"
        self.source.mkdir()
        self.web = self.source / "dist-web-crate"
        for group, names in release.inventory().items():
            (self.source / group).mkdir()
            for name in names:
                content = (release.ROOT / name).read_bytes() if name in ("LICENSE", "NOTICE") else name.encode()
                (self.source / group / name).write_bytes(content)
            release.record(group, self.source / group)

    def reject(self):
        with self.assertRaises(ValueError):
            release.assemble(self.source, self.out)
        self.assertFalse(self.out.exists())

    def test_exact_inventory_and_hashes(self):
        release.assemble(self.source, self.out)
        manifest = self.out / "SHA256SUMS.txt"
        lines = manifest.read_text().splitlines()
        self.assertEqual(len(lines), 19)
        self.assertEqual(len(list(self.out.glob("*.zip"))), 4)
        self.assertEqual(len(list(self.out.glob("*.whl"))), 8)
        self.assertFalse((self.out / release.RECEIPT).exists())
        for line in lines:
            digest, name = line.split("  ")
            self.assertEqual(hashlib.sha256((self.out / name).read_bytes()).hexdigest(), digest)
        with self.assertRaises(FileExistsError):
            release.assemble(self.source, self.out)

    def test_tag_and_versions(self):
        release.check_version("v" + release.VERSION)
        for tag in ["v9.9.9-wrong", "v", "v" + release.VERSION + "-dev"]:
            with self.assertRaises(ValueError):
                release.check_version(tag)
        with patch.object(release, "VERSION", "99.99.99"), self.assertRaises(ValueError):
            release.check_version()

    def test_missing_empty_wrong_version_hidden_or_duplicate(self):
        file = self.web / "tocolo-light.html"
        original = file.read_bytes()
        file.unlink()
        self.reject()
        file.touch()
        self.reject()
        file.write_bytes(original)
        for extra in [self.web / ".unexpected", self.web / "old.crate", self.source / "other",
                      self.source / "dist-windows-x64" / file.name]:
            extra.write_bytes(b"extra")
            self.reject()
            extra.unlink()
        (self.web / "NOTICE").write_bytes(b"stale")
        self.reject()

    def test_candidate_and_transfer_integrity(self):
        with patch.dict(os.environ, GITHUB_SHA="b" * 40):
            self.reject()
        with patch.dict(os.environ, GITHUB_SHA="abcdef"):
            self.reject()
        archive = next(self.web.glob("*.tgz"))
        original = archive.read_bytes()
        archive.write_bytes(b"x" * len(original))
        self.reject()
        archive.write_bytes(original)
        with self.assertRaises(ValueError):
            release.record(self.web.name, self.web)
        receipt = self.web / release.RECEIPT
        receipt.write_bytes((self.source / "dist-windows-x64" / release.RECEIPT).read_bytes())
        self.reject()
        receipt.unlink()
        self.reject()

    def test_auditwheel_must_confirm_arch_and_compatible_glibc(self):
        for arch in ("x86_64", "aarch64"):
            expected = "manylinux_2_28_" + arch
            report = 'pkg.whl is consistent\nwith the following platform tag: "{}".\n'
            check_manylinux(report.format(expected), expected)
            check_manylinux(report.format("manylinux_2_17_" + arch), expected)
            for bad in ("manylinux_2_29_" + arch, "linux_" + arch, "unknown"):
                with self.assertRaises(ValueError):
                    check_manylinux(report.format(bad) + f' requested "{expected}"', expected)
        with self.assertRaises(ValueError):
            check_manylinux(report.format("manylinux_2_28_aarch64"), "manylinux_2_28_x86_64")
        with self.assertRaises(ValueError):
            check_manylinux("incomplete report", expected)

    def test_swapped_producers(self):
        arm = self.source / "dist-manylinux-aarch64"
        intel = self.source / "dist-manylinux-x86_64"
        temporary = self.root / "swap"
        arm.rename(temporary)
        intel.rename(arm)
        temporary.rename(intel)
        self.reject()

    @unittest.skipIf(sys.platform == "win32", "creating symlinks can require developer mode")
    def test_symlink(self):
        path = self.web / "tocolo-light.html"
        path.unlink()
        path.symlink_to(self.web / "LICENSE")
        self.reject()

    def test_builder_platform(self):
        with patch.object(package, "host_tag", return_value="linux_aarch64"):
            with patch.object(package.os, "confstr", return_value="glibc 2.28", create=True):
                self.assertEqual(package.wheel_platform("manylinux_2_28_aarch64"), "manylinux_2_28_aarch64")
                for bad in ("manylinux_2_28_x86_64", "win_arm64", "../tag"):
                    with self.assertRaises(SystemExit):
                        package.wheel_platform(bad)
            with patch.object(package.os, "confstr", return_value="glibc 2.39", create=True):
                with self.assertRaises(SystemExit):
                    package.wheel_platform("manylinux_2_28_aarch64")


if __name__ == "__main__":
    unittest.main()
