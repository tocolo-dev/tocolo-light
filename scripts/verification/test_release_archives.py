"""Offline controls for the portable release receipt and Cargo's final packaging pass."""

import json
import subprocess
import sys
import tarfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from release_archives import receipt, verify

VERSION = "2.1.0"
REV = "a" * 40
CRATE = f"lexcount-{VERSION}.crate"
FULL = f"lexcount-wasm-{VERSION}.tgz"
SLIM = f"lexcount-wasm-slim-{VERSION}.tgz"


def pack(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))


class PortableArchives(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.assets = Path(scratch.name)
        for name in (FULL, SLIM):
            self.pack_wasm(name, VERSION)
        root = f"lexcount-{VERSION}"
        pack(
            self.assets / CRATE,
            {
                f"{root}/Cargo.toml": f'[package]\nname="lexcount"\nversion="{VERSION}"\n'.encode(),
                f"{root}/.cargo_vcs_info.json": json.dumps(
                    {"git": {"sha1": REV}}
                ).encode(),
            },
        )
        with zipfile.ZipFile(self.assets / f"Lexcount.{VERSION}.nupkg", "w") as archive:
            archive.writestr(
                "Lexcount.nuspec",
                f'<package xmlns="urn:test"><metadata><id>Lexcount</id><version>{VERSION}</version></metadata></package>',
            )
            archive.writestr("lib/net10.0/Lexcount.Managed.dll", b"assembly")
        for name, major, marker in (
            ("lexcount", 66, b"java.lang.foreign"),
            ("lexcount-jna", 61, b"com.sun.jna"),
        ):
            for suffix in ("", "-sources"):
                with zipfile.ZipFile(
                    self.assets / f"{name}-{VERSION}{suffix}.jar", "w"
                ) as archive:
                    archive.writestr(
                        "META-INF/MANIFEST.MF", f"Implementation-Version: {VERSION}\r\n"
                    )
                    if suffix:
                        archive.writestr("io/lexcount/Native.java", marker)
                    else:
                        archive.writestr(
                            "io/lexcount/Native.class",
                            bytes.fromhex("cafebabe000000")
                            + bytes([major])
                            + marker.replace(b".", b"/"),
                        )
        self.tested = receipt(self.assets, VERSION, REV)

    def test_missing_and_swapped_managed_outputs(self):
        self.assertEqual(len(self.tested["sha256"]), 8)
        for path in list(self.assets.iterdir()):
            if path.suffix in {".jar", ".nupkg"}:
                data = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(AssertionError, "unexpected archive set"):
                    self.check()
                path.write_bytes(data)
        for suffix, message in (
            ("-sources", "wrong JVM adapter"),
            ("", "JAR class version"),
        ):
            path = self.assets / f"lexcount-jna-{VERSION}{suffix}.jar"
            data = path.read_bytes()
            path.write_bytes(
                (self.assets / f"lexcount-{VERSION}{suffix}.jar").read_bytes()
            )
            with self.assertRaisesRegex(AssertionError, message):
                receipt(self.assets, VERSION, REV)
            path.write_bytes(data)

    def pack_wasm(self, name, version):
        manifest = {"name": name.removesuffix(f"-{VERSION}.tgz"), "version": version}
        pack(
            self.assets / name, {"package/package.json": json.dumps(manifest).encode()}
        )

    def check(self, **kwargs):
        verify(self.assets, VERSION, REV, self.tested, **kwargs)

    def test_replaced_after_smoke_test(self):
        self.check()
        for name in self.tested["sha256"]:
            with self.subTest(name=name):
                archive = self.assets / name
                original = archive.read_bytes()
                archive.write_bytes(original + b"changed")
                with self.assertRaisesRegex(AssertionError, "differ from tested"):
                    self.check()
                archive.write_bytes(original)

    def test_swapped_archives_and_wrong_internal_version(self):
        (self.assets / FULL).write_bytes((self.assets / SLIM).read_bytes())
        with self.assertRaisesRegex(AssertionError, "identity mismatch"):
            receipt(self.assets, VERSION, REV)
        self.pack_wasm(FULL, "2.0.0")
        with self.assertRaisesRegex(AssertionError, "identity mismatch"):
            receipt(self.assets, VERSION, REV)

    def test_unexpected_and_missing_archives(self):
        stale = self.assets / "lexcount-wasm-2.0.0.tgz"
        stale.touch()
        with self.assertRaisesRegex(AssertionError, "unexpected archive set"):
            self.check()
        stale.unlink()
        (self.assets / SLIM).unlink()
        with self.assertRaisesRegex(AssertionError, "unexpected archive set"):
            self.check()

    def test_missing_receipt_and_renamed_build(self):
        for value in (
            {},
            {**self.tested, "revision": "b" * 40},
            {**self.tested, "version": "1.0.0"},
        ):
            with self.assertRaisesRegex(AssertionError, "differ from tested"):
                verify(self.assets, VERSION, REV, value)

    def test_revision_and_rebuilt_crate(self):
        with self.assertRaisesRegex(AssertionError, "stale or dirty"):
            receipt(self.assets, VERSION, "b" * 40)
        rebuilt = self.assets / "package"
        rebuilt.mkdir()
        (rebuilt / CRATE).write_bytes((self.assets / CRATE).read_bytes())
        self.check(rebuilt=rebuilt)
        (rebuilt / CRATE).write_bytes(b"replacement")
        with self.assertRaisesRegex(AssertionError, "rebuilt crate differs"):
            self.check(rebuilt=rebuilt)

    def test_cargo_protocol_releases_token_only_for_exact_publication(self):
        request = {
            "v": 1,
            "kind": "get",
            "registry": {"index-url": "sparse+https://index.crates.io/"},
            "operation": "publish",
            "name": "lexcount",
            "vers": VERSION,
            "cksum": self.tested["sha256"][CRATE],
        }

        def exchange(**overrides):
            provider = Path(__file__).with_name("release_archives.py")
            run = subprocess.run(
                [sys.executable, provider, "--cargo-plugin"],
                input=json.dumps({**request, **overrides}) + "\n",
                capture_output=True,
                text=True,
                check=True,
                env={
                    "LEXCOUNT_PORTABLE_RECEIPT": json.dumps(self.tested),
                    "LEXCOUNT_PUBLISH_TOKEN": "fixture-value",
                },
            )
            hello, result = map(json.loads, run.stdout.splitlines())
            self.assertEqual(hello, {"v": [1]})
            self.assertEqual("", run.stderr)
            return result

        self.assertEqual(exchange()["Ok"]["token"], "fixture-value")
        read = exchange(operation="read")["Ok"]
        self.assertNotEqual(read["token"], "fixture-value")
        self.assertEqual(read["cache"], "never")
        self.assertFalse(read["operation_independent"])
        for change in (
            {"cksum": "b" * 64},
            {"name": "another"},
            {"vers": "2.0.0"},
            {"operation": "yank"},
            {"registry": {"index-url": "sparse+https://example.org/"}},
        ):
            with self.subTest(change=change):
                answer = exchange(**change)
                self.assertIn("Err", answer)
                self.assertNotIn("fixture-value", str(answer))
