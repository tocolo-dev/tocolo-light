"""Checkout provisioning uses reviewed gateway names and bounded, offline-tested I/O."""

import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from common import ROOT, read
from scripts import fetch_tokenizer as fetch


class FetchTokenizer(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name) / "cache"
        self.pin = {
            "sha256": hashlib.sha256(b"good").hexdigest(),
            "bytes": 4,
            "license": "fixture",
            "url": "https://example.invalid/file",
        }
        self.dest = self.cache / self.pin["sha256"]

    def test_reviewed_gateway_names(self):
        models = read(ROOT / "data/models.json")
        pins = read(ROOT / "data/artifacts.json")
        expected = {row["id"]: row.get("artifact") for row in models}
        for group in read(ROOT / "data/openrouter_aliases.json").values():
            for route, target in group.items():
                name = "openrouter/" + route
                self.assertEqual(
                    fetch._resolve_artifact_repo(models, pins, name),
                    expected[target],
                    name,
                )
        self.assertIsNone(
            fetch._resolve_artifact_repo(
                models, pins, "openrouter/deepseek/deepseek-v4-flash:free"
            )
        )

    @patch.object(fetch.subprocess, "Popen")
    def test_invalid_pin_rejected_before_cache_access(self, launch):
        for invalid in ({"sha256": "short"}, {"bytes": -1}, {"bytes": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                fetch._install_pin("fixture", self.pin | invalid, self.cache)
        self.assertFalse(self.cache.exists())
        launch.assert_not_called()

    @patch.object(fetch.subprocess, "Popen")
    def test_local_install_and_verified_hit_need_no_transport(self, launch):
        src = self.cache.parent / "fixture.model"
        src.write_bytes(b"good")
        with redirect_stdout(io.StringIO()):
            fetch._install_pin("fixture", self.pin, self.cache, local=src)
            fetch._install_pin("fixture", self.pin, self.cache)
        self.assertEqual(self.dest.read_bytes(), src.read_bytes())
        launch.assert_not_called()

    def test_curl_auth_is_scoped_to_hugging_face(self):
        with patch.dict(os.environ, {"HF_TOKEN": "fixture"}, clear=True):
            for url, auth in [
                (self.pin["url"], False),
                ("https://huggingface.co/request", True),
            ]:
                cmd, config, env = fetch._curl(url, 4)
                self.assertEqual(cmd[:2], ["curl", "--disable"])
                self.assertNotIn("fixture", " ".join(cmd))
                self.assertNotIn("HF_TOKEN", env)
                self.assertEqual(config is not None, auth)

    def test_only_successful_verified_stream_replaces_the_destination(self):
        self.cache.mkdir()
        self.dest.write_bytes(b"keep")
        for payload, code in [(b"good!", 0), (b"bad!", 0), (b"good", 1), (b"good", 0)]:
            with (
                self.subTest(payload=payload, code=code),
                patch.object(fetch.subprocess, "Popen") as launch,
                redirect_stdout(io.StringIO()),
            ):
                process = launch.return_value.__enter__.return_value
                process.stdin = io.BytesIO()
                process.stdout = io.BytesIO(payload)
                process.wait.return_value = code
                if code or payload != b"good":
                    with self.assertRaises(
                        (ValueError, fetch.subprocess.CalledProcessError)
                    ):
                        fetch._install_pin("fixture", self.pin, self.cache)
                    self.assertEqual(self.dest.read_bytes(), b"keep")
                else:
                    fetch._install_pin("fixture", self.pin, self.cache)
                    self.assertEqual(self.dest.read_bytes(), b"good")
                self.assertEqual(list(self.cache.iterdir()), [self.dest])
