import json
import os
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from release_identity import (
    archive_for,
    check_shared_dependencies,
    check_tags,
    standalone_wheel,
    version,
)

from scripts import package_native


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
        dep = {"name": "unicode-normalization", "version": "0.1.24", "checksum": "a"}
        check_shared_dependencies([dep], [dep, {"name": "pyo3", "version": "0.30.1"}])
        for changed in ({"version": "0.1.25"}, {"checksum": "b"}):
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
            fast = directory / "tocolo_native-2.1.0-cp310-abi3-linux_x86_64.whl"
            fast.touch()
            self.assertEqual(archive_for("wheel", "2.1.0", directory), fast)
            with self.assertRaisesRegex(AssertionError, "missing ctypes"):
                standalone_wheel(fast)
            slow = directory / "ctypes/tocolo_native-2.1.0-py3-none-linux_x86_64.whl"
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
                "wheel": "tocolo_native-{}-py3-none-macosx_11_0_arm64.whl",
                "tocolo-native": "tocolo-native-{}-darwin-arm64.tgz",
                "tocolo-wasm": "tocolo-wasm-{}.tgz",
                "tocolo-wasm-slim": "tocolo-wasm-slim-{}.tgz",
            }.items():
                for tag in ("2.0.0", "2.1.0-rc1", "2.1.01"):
                    (directory / template.format(tag)).touch()
                with self.assertRaisesRegex(AssertionError, "expected one"):
                    archive_for(name, "2.1.0", directory)
                expected = directory / template.format("2.1.0")
                expected.touch()
                self.assertEqual(archive_for(name, "2.1.0", directory), expected)
            (directory / "tocolo-native-2.1.0-linux-x64.tgz").touch()
            with self.assertRaisesRegex(AssertionError, "expected one"):
                archive_for("tocolo-native", "2.1.0", directory)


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


class PackagedPaths(unittest.TestCase):
    def test_remaps_are_whole_arguments_and_preserve_caller_flags(self):
        home = package_native.ROOT / "Cargo home"
        command = package_native.package_cargo({"CARGO_HOME": str(home)})
        self.assertEqual(command[:2], ["cargo", "--config"])
        flags = tomllib.loads(command[2])["build"]["rustflags"]
        self.assertIn(f"--remap-path-prefix={home}=/cargo", flags)
        self.assertIn(f"--remap-path-prefix={package_native.ROOT}=/tocolo", flags)
        for extra, expected in (
            ({}, ["-D", "warnings"]),
            ({"CARGO_ENCODED_RUSTFLAGS": ""}, []),
            ({"CARGO_ENCODED_RUSTFLAGS": "-C\x1flink-arg=a b"}, ["-C", "link-arg=a b"]),
        ):
            env = {"CARGO_HOME": str(home), "RUSTFLAGS": "-D warnings", **extra}
            self.assertEqual(package_native.package_cargo(env), ["cargo"])
            self.assertEqual(
                env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f"), expected + flags
            )

    def test_local_paths_in_compiled_artifacts_stop_packaging(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(package_native, "ROOT", Path(tmp) / "source"),
        ):
            env = {"CARGO_HOME": str(Path(tmp) / "cargo")}
            binary = Path(tmp) / "compiled"
            for path in (package_native.ROOT, Path(env["CARGO_HOME"])):
                binary.write_bytes(b"\x00" + os.fsencode(path / "src/test.rs"))
                with self.assertRaisesRegex(RuntimeError, "local build path"):
                    package_native.check_build_paths(binary, env)
            binary.write_bytes(b"/cargo/registry/foo.rs\x00/tocolo/src/test.rs")
            package_native.check_build_paths(binary, env)

    def test_npm_rejects_missing_notices_or_unexpected_files_before_staging(self):
        expected = {"package.json", "LICENSE", "README.md", "THIRD_PARTY.txt", "x.js"}
        with (
            patch.object(package_native.shutil, "which", return_value="npm"),
            patch.object(package_native.subprocess, "check_output") as pack,
            patch.object(package_native.shutil, "move") as move,
        ):
            for files in (expected - {"THIRD_PARTY.txt"}, expected | {"extra.js"}):
                pack.return_value = json.dumps(
                    [{"files": [{"path": f} for f in files]}]
                )
                with self.assertRaisesRegex(ValueError, "unexpected npm file list"):
                    package_native.pack_npm(Path("stage"), ["x.js"], "candidate.tgz")
            move.assert_not_called()

    def test_notices_include_separate_dependency_copyright(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "COPYRIGHT").write_text("producer copyright")
            dep = {
                "id": "example",
                "source": "registry",
                "name": "dep",
                "version": "1",
                "license": "MIT",
                "manifest_path": str(root / "Cargo.toml"),
            }
            metadata = {
                "packages": [dep],
                "resolve": {"root": "example", "nodes": [dep]},
            }
            self.assertIn(b"producer copyright", package_native.licenses(metadata))

    def test_wheel_metadata_emits_project_urls_and_readme(self):
        pyproject = {
            "project": {
                "name": "tocolo-native",
                "version": package_native.VERSION,
                "requires-python": ">=3.11",
                "license": "MIT",
                "description": "Token counting",
                "keywords": ["tokenizer", "llm"],
                "classifiers": ["Typing :: Typed"],
                "urls": {
                    "Homepage": "https://example.org/tocolo",
                    "Repository": "https://github.com/example/tocolo",
                },
            }
        }
        meta = package_native.wheel_metadata(pyproject, "# Hello\n")
        self.assertIn("Project-URL: Homepage, https://example.org/tocolo\n", meta)
        self.assertIn(
            "Project-URL: Repository, https://github.com/example/tocolo\n", meta
        )
        self.assertTrue(meta.endswith("Description-Content-Type: text/markdown\n\n# Hello\n"))
        del pyproject["project"]["urls"]
        self.assertNotIn("Project-URL:", package_native.wheel_metadata(pyproject, ""))

    def test_wasm_package_manifest_propagates_repository_and_homepage(self):
        from scripts import package_wasm

        plain, files = package_wasm.package_manifest("tocolo-wasm", slim=False)
        self.assertNotIn("repository", plain)
        self.assertNotIn("homepage", plain)
        self.assertEqual(
            files, ["tocolo.js", "tocolo_bg.wasm", "tocolo.d.ts", "tocolo_bg.wasm.d.ts"]
        )
        with_repo, _ = package_wasm.package_manifest(
            "tocolo-wasm-slim",
            slim=True,
            repository="https://github.com/example/tocolo",
            homepage="https://example.org/tocolo",
        )
        self.assertEqual(
            with_repo["repository"],
            {"type": "git", "url": "https://github.com/example/tocolo"},
        )
        self.assertEqual(with_repo["homepage"], "https://example.org/tocolo")
