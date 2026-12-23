"""Negative and positive release guard tests. All assets here are local fixtures."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import package
import release_assets as release
import sync_check
import test_bindings
import verify_local
from check_links import RELEASE, check_packaged_links
from test_packages import check_manylinux


class VerificationTests(unittest.TestCase):
    def test_msbuild_path_preserves_literal_escape_sequences(self):
        self.assertEqual(test_bindings.msbuild_path("Ada's %27 folder"), "Ada%27s %2527 folder")

    def test_package_tools_in_a_clean_checkout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clear=True):
            root = Path(tmp)
            with patch.object(verify_local, "ROOT", root), patch("shutil.which", return_value=None):
                self.assertEqual(verify_local.optional_tools(), ({}, ["TypeScript", ".NET"]))
                os.environ["DOTNET"] = str(root / "custom SDK/dotnet")
                ts = root / "target/ci-tools/typescript-5.9.3.tgz"
                ts.parent.mkdir(parents=True)
                ts.touch()
                self.assertEqual(verify_local.optional_tools(), ({"TYPESCRIPT_TGZ": str(ts)}, []))
                override = root / "other toolchain/typescript.tgz"
                os.environ["TYPESCRIPT_TGZ"] = str(override)
                self.assertEqual(verify_local.optional_tools(), ({"TYPESCRIPT_TGZ": str(override.resolve())}, []))

    def test_go_checks_share_one_library_path(self):
        directory = package.ROOT / "Ada's checkout/target/release"
        loader = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        with patch.object(test_bindings, "RELEASE", directory), patch.object(test_bindings, "run") as run:
            test_bindings.go(race=True)
        self.assertEqual([cmd.args[1] for cmd in run.call_args_list], ["test", "vet", "test"])
        self.assertIn("-race", run.call_args.args)
        for cmd in run.call_args_list:
            self.assertEqual(cmd.kwargs["CGO_LDFLAGS"], "")
            self.assertEqual(cmd.kwargs["LIBRARY_PATH"], directory)
            self.assertEqual(cmd.kwargs[loader], directory)
            self.assertEqual(cmd.kwargs["GOWORK"], "off")
            self.assertEqual(cmd.kwargs["GOPROXY"], "off")


class CatalogTests(unittest.TestCase):
    def test_explicit_upstream_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/models.json").write_text("[]")
            with patch.dict(os.environ, TOCOLO_REPO=tmp):
                self.assertEqual(sync_check.find_tocolo_repo(None), root.resolve())
                with self.assertRaises(SystemExit):
                    sync_check.find_tocolo_repo(str(root / "missing"))

    def test_representatives_and_aliases(self):
        names, aliases = sync_check.parse_local_catalog(package.ROOT / "src/catalog.rs")
        profiles = sync_check.parse_lab_profiles(package.ROOT / "lab/profiles.py")
        sync_check.check_local_routes(names, aliases, profiles)
        with self.assertRaises(ValueError):
            sync_check.check_local_routes(names, aliases, [])
        with self.assertRaises(ValueError):
            sync_check.check_local_routes(names, {}, profiles)
        aliases[profiles[0][1].lower()] = 1
        with self.assertRaises(ValueError):
            sync_check.check_local_routes(names, aliases, profiles)

    def test_optimized_catalog_generator_and_read_only_check(self):
        # Run in a separate interpreter so -O actually removes assertions.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ("data", "src", "docs"):
                (root / directory).mkdir()
            (root / "data/models.json").write_text(
                '[{"id":"Example","backend":"o200k_base","provider":"openai"}]'
            )
            (root / "data/artifacts.json").write_text("{}")
            program = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import catalog
catalog.ROOT = catalog.REF = Path.cwd()
catalog.PROFILES = [("o200k", "Example", "exact")]
catalog.NEIGHBOURS = catalog.CATALOG_EXTENSIONS = {}
catalog.SHORTCUTS = {"o200k": ["gpt"]}
catalog.generate(check=sys.argv[2] == "check")
"""
            cmd = [sys.executable, "-I", "-O", "-c", program, package.ROOT / "lab"]
            subprocess.run([*cmd, "generate"], cwd=root, capture_output=True, check=True)
            _, aliases = sync_check.parse_local_catalog(root / "src/catalog.rs")
            self.assertEqual(set(aliases), {"example", "gpt", "o200k", "openai/example"})
            subprocess.run([*cmd, "check"], cwd=root, capture_output=True, check=True)
            for filename in ("docs/models.md", "src/catalog.rs"):
                path = root / filename
                saved = path.read_bytes()
                path.write_bytes(b"stale")
                result = subprocess.run([*cmd, "check"], cwd=root, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(filename.encode(), result.stderr)
                self.assertEqual(path.read_bytes(), b"stale")
                path.write_bytes(saved)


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
