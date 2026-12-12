import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts import build_catalog as catalog


class Discovery(unittest.TestCase):
    def test_reject_ambiguous_and_invalid_metadata(self):
        for bad in (
            '{"p":{},"p":{"models":{}}}',
            '{"p":{"models":{"id":{"id":"other"}}}}',
            '{"p":{"models":{"id":{"modalities":{"input":"text"}}}}}',
            '{"p":{"models":{"id":{"limit":{"context":true}}}}}',
            '{"p":{"models":{"id":{"cost":{"input":1e500}}}}}',
            '{"p":{"models":{"id":{"cost":{"input":NaN}}}}}',
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                catalog._snapshot(bad.encode())

    def test_specialists_and_provider_collisions(self):
        rows = catalog.discovery(
            {"same": {"provider": "a"}},
            {
                "a": {"models": {"same": {}, "audio": {"type": "speech"}}},
                "b": {
                    "models": {
                        "same": {"canonical_model_id": "b/same"},
                        "new": {"type": "embedding", "release_date": "2026-01"},
                        "proxy": {"canonical_model_id": "a/same"},
                    }
                },
            },
        )
        self.assertEqual([r["id"] for r in rows], ["new", "audio", "same"])
        self.assertEqual(rows[-1]["also_listed_by"], "a")

    def test_missing_tiers_and_overrides_cannot_be_approved(self):
        old = {"a": {"tiers": [{"threshold": 8}, {"threshold": 16}]}}
        for name, old_rates, rates, protected in [
            ("tier", old, {"a": {"tiers": [{"threshold": 8}]}}, {}),
            ("override", {}, {"a": {"input": 1}}, {"pricing": {"a"}}),
        ]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                catalog.reviewed_metadata(
                    {"a": {}},
                    old_rates,
                    {"a": {}},
                    rates,
                    protected=protected,
                    approvals={"pricing": ["a"], "limits": []},
                )


class ReviewAndApply(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        data = root / "data"
        data.mkdir()
        for name in (
            "models",
            "pricing",
            "artifacts",
            "text_mappings",
            "featured_models",
            "pricing_overrides",
        ):
            shutil.copyfile(catalog.ROOT / f"data/{name}.json", data / f"{name}.json")
        self.enterContext(patch.object(catalog, "ROOT", root))
        self.models = data / "models.json"
        self.pricing = data / "pricing.json"
        self.before = (self.models.read_bytes(), self.pricing.read_bytes())
        self.snapshot = root / "snapshot.json"
        self.review = root / "target/review.json"
        self.row = {
            "limit": {"context": 1000, "input": 900, "output": 100},
            "cost": {"input": 1, "output": 2, "cache_read": 0.1},
            "modalities": {"input": ["text"], "output": ["text"]},
        }
        self.preview()

    def preview(self):
        data = {
            "openai": {"models": {"gpt-4o": self.row, "new": {"type": "embedding"}}}
        }
        self.snapshot.write_text(json.dumps(data))
        self.run_review()

    def run_review(self, *argv):
        cmd = [
            "catalog",
            str(self.snapshot),
            "--metadata-review",
            str(self.review),
            *argv,
        ]
        with patch("sys.argv", cmd), redirect_stdout(StringIO()):
            catalog.main()

    def test_report_is_reproducible_and_cannot_clobber_inputs(self):
        contents = self.review.read_bytes()
        self.run_review()
        self.assertEqual(contents, self.review.read_bytes())
        self.assertEqual(json.loads(contents)["discovery"][0]["kind"], "embedding")
        for path in (self.models, self.snapshot):
            self.review = path
            with self.assertRaises(ValueError):
                self.run_review()
        self.assert_unchanged()

    def assert_unchanged(self):
        self.assertEqual(
            (self.models.read_bytes(), self.pricing.read_bytes()), self.before
        )

    def test_approval_checks_snapshot_report_and_selected_field(self):
        args = ("--apply-limits", "gpt-4o")
        with self.assertRaises(ValueError):
            self.run_review(*args, "--apply-pricing", "new")
        self.assert_unchanged()
        self.snapshot.write_bytes(self.snapshot.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.run_review(*args)
        self.preview()
        self.review.write_text("{}")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.run_review(*args)
        self.assert_unchanged()
        self.preview()
        self.run_review(*args)
        previous = json.loads(self.before[0])
        entry = next(row for row in previous if row["id"] == "gpt-4o")
        entry["limits"] = {
            "context_window": 1000,
            "max_input_tokens": 900,
            "max_output_tokens": 100,
        }
        self.assertEqual(json.loads(self.models.read_bytes()), previous)
        self.assertEqual(self.pricing.read_bytes(), self.before[1])

    def test_catalog_edits_invalidate_approval(self):
        self.models.write_bytes(self.models.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.run_review("--apply-pricing", "gpt-4o")
        self.assertEqual(self.pricing.read_bytes(), self.before[1])

    def test_price_approval_cannot_change_models(self):
        self.run_review("--apply-pricing", "gpt-4o")
        old = json.loads(self.before[1])["models"]
        old["gpt-4o"] = {"input": 1000000, "output": 2000000, "cache_read": 100000}
        self.assertEqual(json.loads(self.pricing.read_bytes())["models"], old)
        self.assertEqual(self.models.read_bytes(), self.before[0])

    def test_full_rebuild_keeps_curated_metadata_visible_in_review(self):
        shipped = {m["id"]: m for m in json.loads(self.before[0])}
        snapshot = {}
        # Supply the routes needed for a full rebuild, without a network fixture.
        for name, row in shipped.items():
            provider = snapshot.setdefault(row["provider"], {"models": {}})
            provider["models"][name] = {"modalities": self.row["modalities"]}
        tts = "gemini-2.5-flash-preview-tts"
        embed = "Qwen/Qwen3-VL-Embedding-2B"
        vl = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
        snapshot["google"]["models"][tts]["limit"] = {"context": 8192, "output": 16384}
        snapshot["Qwen"]["models"][embed]["limit"] = {"context": 32768}
        snapshot["nvidia"]["models"][vl]["cost"] = {"input": 1, "output": 2}
        snapshot["openai"]["models"]["gpt-4o"] = self.row
        self.snapshot.write_text(json.dumps(snapshot))
        self.run_review()
        review = json.loads(self.review.read_bytes())
        for field, name in (("limits", tts), ("limits", embed), ("pricing", vl)):
            change = review[field][name]
            self.assertNotEqual(change["before"], change["candidate"])
            self.assertFalse(change["eligible"])
        self.assert_unchanged()

        catalog._rebuild(self.snapshot)
        rebuilt = {m["id"]: m for m in json.loads(self.models.read_bytes())}
        prices = json.loads(self.pricing.read_bytes())["models"]
        for name in (tts, embed):
            self.assertEqual(rebuilt[name]["limits"], shipped[name]["limits"])
        self.assertEqual(prices[vl], json.loads(self.before[1])["models"][vl])
        self.assertEqual(rebuilt["gpt-4o"]["limits"]["context_window"], 1000)
        self.assertEqual(prices["gpt-4o"]["input"], 1_000_000)

    def test_malformed_tiers_cannot_be_silently_dropped(self):
        self.row["cost"]["tiers"] = [{"tier": {"size": 16, "type": "unknown"}}]
        self.preview()
        with self.assertRaisesRegex(ValueError, "Cannot apply"):
            self.run_review("--apply-pricing", "gpt-4o")
        self.assert_unchanged()
