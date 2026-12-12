import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import package_native

from release_identity import (
    archive_for,
    check_shared_dependencies,
    check_tags,
    standalone_wheel,
    version,
)


class ReleaseIdentity(unittest.TestCase):
    def test_versions(self):
        self.assertTrue(version())

    def test_node_lock_drift(self):
        import release_identity as identity

        original = identity.read

        def stale(path):
            item = original(path)
            if path.name == "package-lock.json":
                item["packages"][""][key] = {}
            return item

        for key in ("dependencies", "engines"):
            with (
                self.subTest(key=key),
                patch.object(identity, "read", stale),
                self.assertRaisesRegex(AssertionError, f"{key} do not match"),
            ):
                version()

    def test_extension_uses_the_same_pinned_engine_dependencies(self):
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

    def test_primary_wheel_requires_matching_standalone_runtime(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fast = directory / "lexcount_native-2.1.0-cp310-abi3-linux_x86_64.whl"
            fast.touch()
            self.assertEqual(archive_for("wheel", "2.1.0", directory), fast)
            with self.assertRaisesRegex(AssertionError, "missing ctypes"):
                standalone_wheel(fast)
            slow = directory / "ctypes/lexcount_native-2.1.0-py3-none-linux_x86_64.whl"
            slow.parent.mkdir()
            slow.touch()
            self.assertEqual(standalone_wheel(fast), slow)
            self.assertEqual(standalone_wheel(slow), slow)
            (directory / slow.name).touch()
            with self.assertRaisesRegex(AssertionError, "expected one"):
                archive_for("wheel", "2.1.0", directory)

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


class WheelSelection(unittest.TestCase):
    def plan(self, *args, supported=True):
        with (
            patch("sys.argv", ["package_native.py", *args]),
            patch.object(
                package_native, "supports_accelerator", return_value=supported
            ),
            patch.object(package_native, "build") as build,
        ):
            package_native.main()
            return [
                (
                    item.args[0],
                    item.kwargs.get("accelerated", False),
                    item.kwargs.get("directory", package_native.DIST).name,
                )
                for item in build.call_args_list
            ]

    def test_default_includes_standalone_and_accelerated(self):
        self.assertEqual(
            self.plan(), [("both", False, "ctypes"), ("wheel", True, "dist")]
        )
        self.assertEqual(self.plan("--only", "wheel"), [("wheel", True, "dist")])
        self.assertEqual(self.plan("--only", "ctypes"), [("wheel", False, "ctypes")])

    def test_explicit_library_or_unsupported_interpreter_uses_ctypes(self):
        self.assertEqual(self.plan(supported=False), [("both", False, "dist")])
        self.assertEqual(
            self.plan("--only", "wheel", "--prebuilt-lib", "custom.so"),
            [("wheel", False, "dist")],
        )
