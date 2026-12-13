"""Offline checks for reference ingestion, probe paths and build provenance."""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import recorded_requests
import run
import worker
from common import expect, quickstart

# These tests exercise input handling without requiring the optional oracle SDKs.
with patch.dict(
    sys.modules, {k: Mock() for k in ("tocolo", "oracles", "tiktoken", "tokenizers")}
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

    def test_gemini_media_is_one_reconciled_component(self):
        usage = {
            "promptTokenCount": 576,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 56},
                {"modality": "IMAGE", "tokenCount": 520},
            ],
            "totalTokenCount": 600,
            "candidatesTokenCount": 21,
            "thoughtsTokenCount": 3,
        }
        self.assertEqual(recorded_requests.gemini(usage, "pdf"), 520)
        self.assertEqual(recorded_requests.gemini(usage, "total"), 576)
        for override in (
            {"cachedContentTokenCount": 1},
            {"toolUsePromptTokenCount": 1},
            {"promptTokenCount": 577},
            {"promptTokensDetails": []},
            {"thoughtsTokenCount": 3.0},
            {"totalTokenCount": 621},
        ):
            with self.subTest(override=override), self.assertRaises(AssertionError):
                recorded_requests.gemini(usage | override, "pdf")

    def test_openai_preflight_and_generation_receipts_are_not_interchangeable(self):
        base = "https://api.openai.com/v1/"
        preflight = urlsplit(base + "responses/input_tokens")
        chat = urlsplit(base + "chat/completions")
        count = {"object": "response.input_tokens", "input_tokens": 82}
        usage = {"prompt_tokens": 36, "completion_tokens": 4, "total_tokens": 40}
        reply = {"object": "chat.completion", "usage": usage}
        compare = recorded_requests.openai
        self.assertEqual(compare("input_tokens", preflight, count, "total"), 82)
        self.assertEqual(compare("chat", chat, reply, "total"), 36)
        for route, endpoint, body in [
            ("responses", preflight, count),
            ("input_tokens", chat, count),
            ("chat", preflight, reply),
            ("chat", chat._replace(netloc="other.example"), reply),
            ("chat", chat, reply | {"usage": usage | {"total_tokens": 41}}),
            ("input_tokens", preflight, count | {"input_tokens": True}),
        ]:
            with self.subTest(route=route), self.assertRaises(AssertionError):
                compare(route, endpoint, body, "total")

    def test_messages_replay_counts_cache_creation_once_and_requires_direct_host(self):
        counter = Mock()
        counter.anthropic_messages_detailed.return_value = {
            "total": 76, "quality": "estimate", "breakdown": {"text": 76},
        }
        data = {"model": "example", "messages": [{"role": "user", "content": "hello"}]}
        usage = {
            "input_tokens": 4,
            "cache_read_input_tokens": 52,
            "cache_creation_input_tokens": 19,
            "cache_creation": {"ephemeral_5m_input_tokens": 19},
        }
        request = {
            "uri": "https://api.anthropic.com/v1/messages",
            "method": "POST",
            "body": {"content": data},
        }
        response = {"model": "example", "type": "message", "usage": usage}
        pair = {
            "request": request,
            "response": {"status": 200, "body": {"content": response}},
        }
        args = (
            counter,
            self.pin | {"model": "example", "route": "messages"},
            {"field": "total", "index": 0},
            pair,
        )
        row = recorded_requests.compare(*args)
        self.assertEqual((row["observed"], row["error"]), (75, 1))
        self.assertEqual(row["local_total"], row["breakdown"]["text"])
        self.assertNotIn("hello", str(row))
        for obj, override in [
            (request, {"uri": "https://gateway.invalid/v1/messages"}),
            (response, {"model": "other"}),
            (data, {"stream": True}),
            (usage, {"server_tool_use": {"web_search_requests": 1}}),
            (usage, {"cache_read_input_tokens": -2}),
        ]:
            with patch.dict(obj, override), self.assertRaises(AssertionError):
                recorded_requests.compare(*args)
        counter.anthropic_messages_detailed.assert_called_once_with(data)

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
        archive = target / "package/tocolo-1.0.0.crate"

        def command(cmd, *, env, **kwargs):
            self.assertEqual(Path(env["CARGO_TARGET_DIR"]), target)
            self.assertEqual(Path(env["TOCOLO_LIBRARY"]).parent, target / "release")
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
