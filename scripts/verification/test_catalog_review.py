import json
import unittest
from scripts.build_catalog import (
    ROOT,
    _checkpoint_media,
    add_pinned,
    modality_review,
    reviewed_metadata,
)


class CatalogReview(unittest.TestCase):
    def test_pinned_additions_preserve_existing_models_and_require_provenance(self):
        current = [
            {
                "id": "A/old",
                "backend": "inferred",
                "vision": "old",
                "limits": {"context_window": 256},
            }
        ]
        name = "A/new"
        pin = {"revision": "1" * 40, "license": "mit", "sha256": "2" * 64, "bytes": 1}
        row = {
            "provider": "A",
            "task": "embedding",
            "backend": "artifact",
            "artifact": name,
            "source": f"https://huggingface.co/{name}/tree/{pin['revision']}",
        }
        featured = {"A/old": {"backend": "proxy"}, name: row}
        result = add_pinned(current, featured, {name: pin})
        # Tied tokenizer bytes do not imply matching processor configurations.
        visual = {**pin, "vision": "phi4_multimodal", "vision_models": [name]}
        self.assertNotIn("vision", add_pinned(current, featured, {name: pin})[name])
        added_media = add_pinned(current, featured, {name: visual})[name]
        self.assertEqual(added_media["vision"], "phi4_multimodal")
        self.assertEqual(added_media["audio"], {"input": "phi4_multimodal"})
        self.assertEqual(result["A/old"], current[0])
        self.assertEqual(result[name]["artifact"], name)
        self.assertNotIn("source", result[name])
        with_template = {**pin, "user_template": {"models": [name]}}
        added = add_pinned(current, featured, {name: with_template})
        self.assertTrue(added[name]["single_user"])
        self.assertNotIn("single_user", result[name])
        self.assertEqual(
            add_pinned(list(result.values()), featured, {name: pin}), result
        )
        # A provider may publish a tokenizer-only repo for a named API route.
        route = {"hosted": row}
        hosted = add_pinned(current, route, {name: {**pin, "asset_only": True}})
        self.assertEqual(hosted["hosted"]["artifact"], name)
        with self.assertRaises(ValueError):
            add_pinned(current, route, {name: pin})
        for invalid in (
            {"source": "main"},
            {"vision": "unreviewed"},
            {"artifact": "A/other"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                add_pinned(current, {name: {**row, **invalid}}, {name: pin})
        for invalid in (
            {},
            {**pin, "revision": "3" * 40},
            {**pin, "sha256": "missing"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                add_pinned(current, featured, {name: invalid})
        with self.assertRaises(ValueError):
            add_pinned([{"id": name.upper()}], featured, {name: pin})

    def test_raw_checkpoint_additions_restore_reviewed_media_rules(self):
        data = ROOT / "data"
        pins = json.loads((data / "artifacts.json").read_bytes())
        featured = json.loads((data / "featured_models.json").read_bytes())
        shipped = json.loads((data / "models.json").read_bytes())
        names = {
            "MiniMaxAI/MiniMax-M3.1-Flash",
            "mistralai/Mistral-Multimodal-Embed-1B",
            "microsoft/Phi-4-multimodal-instruct",
            "nvidia/Nemotron-3.5-Embed-1B-BF16",
            "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
        }
        restored = add_pinned([], {name: featured[name] for name in names}, pins)
        expected = {row["id"]: row for row in shipped if row["id"] in names}
        self.assertEqual(restored, expected)

    def test_ministral_requires_the_direct_reasoning_checkpoint_and_pinned_tekken(self):
        name = "mistralai/Ministral-3-14B-Reasoning-2512"
        rev = "1" * 40
        row = {
            "provider": "mistralai",
            "task": "reasoning",
            "backend": "artifact",
            "artifact": name,
            "source": f"https://huggingface.co/{name}/tree/{rev}",
        }
        pin = {
            "revision": rev,
            "license": "apache-2.0",
            "sha256": "2" * 64,
            "bytes": 1,
            "format": "tekken",
            "url": f"https://huggingface.co/{name}/resolve/{rev}/tekken.json",
        }
        result = add_pinned([], {name: row}, {name: pin})
        self.assertEqual(result[name]["task"], "reasoning")
        for url in (
            pin["url"].replace(rev, "main"),
            pin["url"].replace("tekken", "tokenizer"),
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                add_pinned([], {name: row}, {name: {**pin, "url": url}})
        with self.assertRaises(ValueError):
            add_pinned([], {name: {**row, "task": "embedding"}}, {name: pin})
        with self.assertRaises(ValueError):
            add_pinned([], {"alias": row}, {name: {**pin, "asset_only": True}})

    def test_deberta_requires_the_direct_checkpoint_and_pinned_vocabulary(self):
        name = "microsoft/deberta-v3-base"
        rev = "1" * 40
        row = {
            "provider": "microsoft",
            "task": "decision",
            "backend": "artifact",
            "artifact": name,
            "source": f"https://huggingface.co/{name}/tree/{rev}",
        }
        pin = {
            "revision": rev,
            "license": "mit",
            "sha256": "2" * 64,
            "bytes": 1,
            "format": "deberta_transformers_5_23",
            "url": f"https://huggingface.co/{name}/resolve/{rev}/spm.model",
        }
        self.assertEqual(
            add_pinned([], {name: row}, {name: pin})[name]["task"], "decision"
        )
        for bad in (
            {"format": "sentencepiece"},
            {"url": pin["url"].replace(rev, "main")},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                add_pinned([], {name: row}, {name: {**pin, **bad}})
        with self.assertRaises(ValueError):
            add_pinned([], {name: {**row, "task": "embedding"}}, {name: pin})
        with self.assertRaises(ValueError):
            add_pinned([], {"alias": row}, {name: {**pin, "asset_only": True}})

    def test_preserve_routes_and_report_new_candidates(self):
        current = {"a": {"backend": "proxy", "limits": {"context_window": 8}}, "b": {}}
        proposed = {
            "a": {"backend": "o200k_base", "limits": {"context_window": 16}},
            "c": {"id": "c", "backend": "artifact"},
        }
        models, rates, review = reviewed_metadata(
            current,
            {"b": {"input": 200}},
            proposed,
            {"a": {"input": 9}, "c": {"input": 4}},
        )
        self.assertEqual(models["a"]["backend"], "proxy")
        self.assertEqual(models["a"]["limits"]["context_window"], 16)
        self.assertEqual(current["a"]["limits"]["context_window"], 8)
        self.assertEqual(set(models), {"a", "b"})
        self.assertEqual(set(rates), {"a", "b"})
        self.assertEqual(review["new_candidates"], [proposed["c"]])
        self.assertEqual(review["missing_identifiers"], ["b"])
        self.assertIn("backend", review["route_changes"]["a"])

    def test_missing_metadata_and_provider_changes_do_not_overwrite_rates(self):
        current = {"a": {"provider": "one"}, "b": {"limits": {"context_window": 8}}}
        previous = {"a": {"input": 5}, "b": {"input": 10}}
        models, rates, review = reviewed_metadata(
            current, previous, {"a": {"provider": "two"}, "b": {}}, {"a": {"input": 1}}
        )
        self.assertEqual(models, current)
        self.assertEqual(rates, previous)
        self.assertIsNone(review["pricing"]["b"]["candidate"])
        self.assertIsNone(review["limits"]["b"]["candidate"])

    def test_partial_replacements_require_review(self):
        current = {"a": {"limits": {"context_window": 128, "max_input_tokens": 64}}}
        previous = {"a": {"input": 5, "output": 8, "cache_read": 2}}
        candidate = {"a": {"limits": {"context_window": 256}}}
        models, rates, review = reviewed_metadata(
            current, previous, candidate, {"a": {"input": 4}}
        )
        self.assertEqual(models, current)
        self.assertEqual(rates, previous)
        self.assertEqual(review["limits"]["a"]["candidate"], candidate["a"]["limits"])
        self.assertEqual(review["pricing"]["a"]["candidate"], {"input": 4})

    def test_media_gaps_distinguish_frame_fallback_and_audio_direction(self):
        row = {"id": "a", "provider": "p", "task": "generation", "vision": "v"}
        snapshot = {
            "p": {
                "models": {"a": {"modalities": {"input": ["image", "video", "audio"]}}}
            }
        }
        self.assertFalse(modality_review([{**row, "provider": "other"}], snapshot))
        gap = modality_review([{**row, "audio": {"output": "out"}}], snapshot)["a"]
        self.assertEqual(gap["missing"], ["audio", "video"])
        self.assertTrue(gap["frame_fallback"])
        embedding = {**row, "task": "embedding", "audio": {"input": "in"}}
        self.assertFalse(modality_review([embedding], snapshot)["a"]["frame_fallback"])
        self.assertFalse(modality_review([{**embedding, "video": "clip"}], snapshot))

    def test_command_a_vision_preserves_the_image_only_rule(self):
        name = "command-a-vision-07-2025"
        row = {"id": name, "provider": "cohere", "task": "generation"}
        _checkpoint_media(row)
        self.assertEqual(row.get("vision"), "cohere_command_a")
        self.assertNotIn("video", row)
        snapshot = {
            "cohere": {"models": {name: {"modalities": {"input": ["image", "video"]}}}}
        }
        gap = modality_review([row], snapshot)[name]
        self.assertEqual(gap["missing"], ["video"])
        self.assertFalse(gap["frame_fallback"])
