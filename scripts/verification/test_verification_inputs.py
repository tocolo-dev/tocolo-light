"""Offline checks for reference ingestion, probe paths and build provenance."""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import run
import worker
from common import expect, quickstart

# These tests exercise input handling without requiring the optional oracle SDKs.
with patch.dict(
    sys.modules, {k: Mock() for k in ("lexcount", "oracles", "tiktoken", "tokenizers")}
):
    import contracts
    import inventory


class VerificationInputs(unittest.TestCase):
    def test_array_contract_checks_length_order_and_type(self):
        values = [{"a": 1, "extra": None}, {"a": 0}]
        expect(values, [{"a": 1}, {"a": 0}])
        for actual in (values[:1], values[::-1], [{"a": True}, {"a": 0}], {}):
            with self.assertRaises(AssertionError):
                expect(actual, [{"a": 1}, {"a": 0}])

    def test_require_one_runnable_example(self):
        doc = self.root / "README.md"
        code = "```rust\nfn main() {}\n```\n"
        doc.write_text(code)
        self.assertEqual(quickstart("rust", self.root), "fn main() {}\n")
        for text in ("", code * 2, code[:-4], "```rust\n\n```"):
            doc.write_text(text)
            with self.assertRaises(AssertionError):
                quickstart("rust", self.root)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.pin = {
            "file": "processor.json",
            "sha256": hashlib.sha256(b"verified").hexdigest(),
            "url": "https://example.invalid/processor.json",
        }

    def test_corruption_probe_requires_valid_digest_first(self):
        pin = {"sha256": "z" * 64}
        with (
            patch.object(inventory, "read", side_effect=[[], {"origin": pin}]),
            patch.object(inventory, "corrupt_check") as probe,
            self.assertRaisesRegex(AssertionError, "invalid artifact SHA-256"),
        ):
            inventory.run(self.root)
        probe.assert_not_called()

    def test_reference_requires_a_plain_filename_and_digest(self):
        with patch.object(worker.subprocess, "run") as fetch:
            for values in ({"file": "dir/file"}, {"sha256": "short"}):
                with self.subTest(values=values), self.assertRaises(AssertionError):
                    worker.fetch_reference(self.root, self.pin | values)
            fetch.assert_not_called()

    def test_only_verified_downloads_replace_cached_bytes(self):
        path = self.root / self.pin["file"]
        path.write_bytes(b"old")
        replies = iter([b"incomplete", b"verified"])

        def download(cmd, check):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(next(replies))

        with patch.object(worker.subprocess, "run", side_effect=download) as fetch:
            with self.assertRaisesRegex(AssertionError, "reference digest differs"):
                worker.fetch_reference(self.root, self.pin)
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(self.root.iterdir()), [path])
            worker.fetch_reference(self.root, self.pin)
            self.assertEqual(path.read_bytes(), b"verified")
            worker.fetch_reference(self.root, self.pin)
            self.assertEqual(fetch.call_count, 2)

    def test_processor_config_checked_before_parsing(self):
        (self.root / self.pin["file"]).write_bytes(b"{}")
        with (
            patch.object(contracts, "read", return_value=[self.pin]),
            patch.object(contracts.json, "loads") as parse,
            self.assertRaises(AssertionError),
        ):
            contracts.processor_config(self.root, self.pin["file"])
        parse.assert_not_called()

    def test_resize_parses_only_the_bytes_it_verified(self):
        source = b"def smart_resize(n): return max(1, n)"
        path = Mock()
        path.read_bytes.return_value = source
        resize = contracts.load_resize(path, hashlib.sha256(source).hexdigest())
        self.assertEqual(resize(0), 1)
        path.read_bytes.assert_called_once_with()
        with (
            patch.object(contracts.ast, "parse") as parse,
            self.assertRaises(AssertionError),
        ):
            contracts.load_resize(path, "0" * 64)
        parse.assert_not_called()

    def test_custom_cargo_target_for_packaging_and_consumers(self):
        (self.root / "Cargo.toml").write_text('[package]\nversion = "1.0.0"\n')
        target = self.root / "isolated"
        archive = target / "package/lexcount-1.0.0.crate"

        def command(cmd, *, env, **kwargs):
            self.assertEqual(Path(env["CARGO_TARGET_DIR"]), target)
            self.assertEqual(Path(env["LEXCOUNT_LIBRARY"]).parent, target / "release")
            if cmd[:2] == ["cargo", "package"]:
                archive.parent.mkdir(parents=True)
                archive.write_bytes(b"new package")
            if "--manifest-path" in cmd:
                self.assertIn(str(archive.with_suffix("") / "Cargo.toml"), cmd)
            return SimpleNamespace(returncode=0)

        args = SimpleNamespace(
            out=self.root / "out", lanes=["rust"], maintenance_minutes=0
        )
        with (
            patch.object(run, "ROOT", self.root),
            patch.dict(os.environ, CARGO_TARGET_DIR="isolated"),
            patch.object(run, "source_identity", return_value={}),
            patch.object(run, "subprocess", Mock(run=command)),
        ):
            self.assertEqual(run.run(args), 0)
        self.assertTrue(archive.is_file())
