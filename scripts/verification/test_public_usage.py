import hashlib
import tempfile
import unittest
from pathlib import Path

from common import ROOT, read
from public_usage import (
    MANIFEST,
    compare,
    fingerprint,
    recordings,
    selection,
    summarize,
)


class PublicUsageTests(unittest.TestCase):
    def test_release_cases_also_in_the_larger_replay(self):
        manifest = read(MANIFEST)
        listed = selection(manifest)
        catalog = {m["id"] for m in read(ROOT / "data/models.json")}
        for case in manifest["groups"].values():
            if "local_model" in case:
                self.assertIn(case["local_model"], catalog)
        for ref in read(ROOT / "verification/references.json"):
            if ref["file"].startswith(("direct-", "router-")):
                base = f"https://raw.githubusercontent.com/agentjido/req_llm/{manifest['revision']}/test/support/fixtures/"
                self.assertIn(ref["url"].removeprefix(base), listed)

    def test_authenticate_whole_selection_before_parsing_any_input(self):
        data = b'{"provider": "test"}'
        digest = hashlib.sha256(data).hexdigest()
        first, second = "test/m/first.json", "test/m/second.json"
        manifest = {
            "revision": "abc",
            "groups": {"test/m": {"cases": ["first", "second"]}},
            "files_sha256": fingerprint({first: digest, second: digest}),
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            folder = root / "test/support/fixtures"
            (folder / first).parent.mkdir(parents=True)
            (folder / first).write_bytes(data)
            (folder / second).write_bytes(b"damaged")
            with self.assertRaisesRegex(AssertionError, "expected ReqLLM"):
                next(recordings(root, manifest))
            (folder / second).write_bytes(data)
            self.assertEqual(len(list(recordings(root, manifest))), 2)
            manifest["groups"]["test/m"]["cases"].append("first")
            with self.assertRaisesRegex(AssertionError, "duplicate recording"):
                selection(manifest)

    def test_same_body_different_models_and_paired_changes(self):
        common = dict(
            provider="google",
            endpoint="generateContent",
            observed=8,
            wire_sha256="same",
        )
        a = dict(common, model="a", recording_sha256="a", error=0, local=8)
        b = dict(common, model="b", recording_sha256="b", error=-2, local=6)
        before = [dict(a, local=10, error=2), dict(b, local=8, error=0)]
        changes = compare([a, b], before)
        stats = summarize([a, b], changes)["google/generateContent"]
        self.assertEqual(
            (stats["matches"], stats["under"], stats["max_error"]), (1, 1, 0)
        )
        self.assertEqual((stats["improved"], stats["worsened"]), (1, 1))
        with self.assertRaisesRegex(AssertionError, "duplicate request"):
            summarize([a, a])
        for bad in ([a], [a, a], [a, dict(b, model="c")], [a, dict(b, error=0)]):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(AssertionError, "baseline"),
            ):
                compare([a, b], bad)
