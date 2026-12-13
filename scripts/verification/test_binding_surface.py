"""Keep the shared case pack aligned with the tagged Rust request enum."""

import json
import re
import unittest
from unittest.mock import patch
from common import ROOT, operation_cases, read
from packages import check_example, rejection_message
from run import PR_MODELS


class BindingSurface(unittest.TestCase):
    def test_media_types_cover_the_runtime(self):
        node = (ROOT / "bindings/node/index.d.ts").read_text()
        python = (ROOT / "bindings/python/tocolo/types.py").read_text()
        rust = (ROOT / "src/media.rs").read_text()

        def union(name):
            values = node.split(f"export type {name} =", 1)[1].split(";", 1)[0]
            return set(re.findall(r"""['"](\w+)['"]""", values))

        video = {m["video"] for m in read(ROOT / "data/models.json") if m.get("video")}
        self.assertEqual(union("VideoRule"), video)
        detail = rust.split("pub enum Detail {", 1)[1].split("\n}", 1)[0]
        variants = re.findall(r"^    ([A-Z]\w+),", detail, re.MULTILINE)
        expected = {name.lower() for name in variants}
        self.assertTrue(expected)
        self.assertEqual(union("Detail"), expected)
        literals = python.split("Detail: TypeAlias = Literal[", 1)[1].split("]", 1)[0]
        self.assertEqual(set(re.findall(r"""['"](\w+)['"]""", literals)), expected)

    def test_package_rejects_stale_pin_metadata_even_with_matching_digest(self):
        runtime = {
            "sha256": "0" * 64,
            "bytes": 4,
            "license": "fixture",
            "revision": "r1",
            "url": "https://example.invalid/file",
            "format": "sentencepiece",
            "user_template": {
                "style": "delimited",
                "sha256": "1" * 64,
                "fixed_tokens": 1,
            },
        }
        source = {
            **runtime,
            "asset_only": True,
            "user_template": {**runtime["user_template"], "models": ["fixture"]},
        }

        def verify(pin):
            output = "ok\n" + json.dumps([[], {"fixture": pin}])
            with patch("packages.read", side_effect=[[], {"fixture": source}]):
                check_example(output, "ok")

        verify(runtime)
        for field, value in (
            ("url", None),
            ("format", "tiktoken"),
            ("embedding_special_tokens", 2),
            ("user_template", {**runtime["user_template"], "trim": True}),
        ):
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(AssertionError, field),
            ):
                verify({**runtime, field: value})

    def test_rejections_match_decoded_errors_only(self):
        # System.Text.Json escapes even ASCII backticks by default.
        error = "unknown field `contents` in 서울"
        self.assertEqual(
            rejection_message(
                r'{"error":"unknown field \u0060contents\u0060 in \uc11c\uc6b8","other":"extra"}'
            ),
            error,
        )
        self.assertEqual(rejection_message(error), error)
        with self.assertRaises(AssertionError):
            rejection_message('{"message":"unknown field"}')

    def test_pr_sources_cover_every_reranker_recipe(self):
        pins = read(ROOT / "data/artifacts.json")
        ids = {m["id"]: m for m in read(ROOT / "data/models.json")}
        sources = {pins[ids[n]["artifact"]]["sha256"] for n in PR_MODELS}
        pairs = read(ROOT / "tests/fixtures/rerank_pairs.json")
        self.assertFalse({g["sha256"] for g in pairs["groups"]} - sources)

    def test_every_operation_has_a_contract(self):
        source = (ROOT / "src/ffi.rs").read_text()
        body = source.split("enum Request {", 1)[1].split("\n}", 1)[0]
        # All variants are struct variants with optional Serde tag overrides.
        # Check this assumption rather than silently skipping a new shape.
        variants = re.findall(
            r'^(?:    #\[serde\(rename = "([^"]+)"\)\]\n)?    ([A-Z]\w+) \{',
            body,
            re.MULTILINE,
        )
        self.assertEqual(
            len(variants), len(re.findall(r"^    [A-Z]", body, re.MULTILINE))
        )
        tags = {
            alias or re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
            for alias, name in variants
        }
        self.assertEqual(tags, {case["payload"]["op"] for case in operation_cases()})

    def test_exact_pins_have_reference_vectors(self):
        pins = read(ROOT / "data/artifacts.json")
        vectors = read(ROOT / "tests/fixtures/vectors.json")
        for model in read(ROOT / "data/models.json"):
            if model["backend"] == "artifact":
                with self.subTest(model=model["id"]):
                    digest = pins[model["artifact"]]["sha256"]
                    self.assertIn(digest, vectors["counts"])
                    self.assertEqual(
                        len(vectors["counts"][digest]), len(vectors["texts"])
                    )
