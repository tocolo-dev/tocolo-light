"""Keep the shared case pack aligned with the tagged Rust request enum."""

import re
import unittest
from common import ROOT, operation_cases, read


class BindingSurface(unittest.TestCase):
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
