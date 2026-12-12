import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from release_identity import archive_for, check_shared_dependencies, check_tags, version


class ReleaseIdentity(unittest.TestCase):
    def test_versions(self):
        self.assertTrue(version())

    def test_optional_extension_uses_the_same_pinned_engine_dependencies(self):
        dep = dict(name="unicode-normalization", version="0.1.24", checksum="a")
        check_shared_dependencies([dep], [dep, dict(name="pyo3", version="0.30.1")])
        for changed in (dict(version="0.1.25"), dict(checksum="b")):
            with self.assertRaisesRegex(AssertionError, "dependency drift"):
                check_shared_dependencies([dep], [dep | changed])

    def test_existing_tag_cannot_be_repurposed(self):
        for tag in ("v2.1.0", "bindings/go/v2.1.0"):
            with self.assertRaisesRegex(AssertionError, "another commit"):
                check_tags("2.1.0", "new", {tag: "old"})
            check_tags("2.1.0", "new", {tag: "new"})

    def test_mismatched_requested_tag(self):
        with self.assertRaisesRegex(AssertionError, "expected"):
            check_tags("2.1.0", "new", {}, "v2.0.0")

    def test_only_current_archives_are_eligible(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name, template in {
                "wheel": "lexcount_native-{}-py3-none-macosx_11_0_arm64.whl",
                "lexcount-native": "lexcount-native-{}-darwin-arm64.tgz",
                "lexcount-wasm": "lexcount-wasm-{}.tgz",
                "lexcount-wasm-slim": "lexcount-wasm-slim-{}.tgz",
            }.items():
                for tag in ("2.0.0", "2.1.0-rc1", "2.1.01"):
                    (directory / template.format(tag)).touch()
                with self.assertRaisesRegex(AssertionError, "expected one"):
                    archive_for(name, "2.1.0", directory)
                expected = directory / template.format("2.1.0")
                expected.touch()
                self.assertEqual(archive_for(name, "2.1.0", directory), expected)
            (directory / "lexcount-native-2.1.0-linux-x64.tgz").touch()
            with self.assertRaisesRegex(AssertionError, "expected one"):
                archive_for("lexcount-native", "2.1.0", directory)
