"""Small checks for the experimental calibration, routing and comparison tool."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import confirm_report
import machine_inputs
import machine_preview as candidate
import number_inputs
import numpy as np
import preview
import try_preview


class MachineTest(unittest.TestCase):
    def test_reproducible_generators(self):
        for name, make in machine_inputs.GENERATORS.items():
            rng = random.Random(1034)
            other = random.Random(1034)
            for _ in range(16):
                text = make(rng)
                self.assertEqual(text, make(other))
                self.assertTrue(text.encode())
                if name == "serialized":
                    self.assertIsInstance(json.loads(text), (dict, list))
                if name == "numbers":
                    self.assertTrue(text.isascii() and text.isdigit())

    def test_numeric_shapes(self):
        samples = number_inputs.samples()
        self.assertEqual(len(samples), len({s for _, s in samples}))
        for kind, s in samples:
            self.assertTrue(s)
            self.assertEqual(kind != "mixed", s.isascii() and s.isdigit())
            self.assertEqual(kind == "uniform", len(set(s)) == 1)
        sizes = {len(s) for k, s in samples if k == "random"}
        self.assertTrue({2047, 2048, 2049, 4095, 4096, 4097, 8192} <= sizes)

    def test_disjoint_builds(self):
        for i in preview.EXACT:
            for revised in (False, True):
                self.assertFalse(
                    set(candidate.filenames(i).values())
                    & set(preview.filenames(i, revised=revised).values())
                )
                self.assertNotEqual(
                    candidate.destination(i), preview.destination(i, revised=revised)
                )
        with (
            patch.object(candidate, "PARAMETERS") as catalog,
            patch.object(candidate, "digest", return_value="bad"),
            self.assertRaises(ValueError),
        ):
            catalog.read_bytes.return_value = json.dumps(
                {"o200k": {"machine-corrected": "fixed", "machine-delta": "extra"}}
            ).encode()
            candidate.verify(0)

    def test_group_ids(self):
        meta = [
            ["a", "math_problem", 0],
            ["a", "math_solution", 0],
            ["a", "math_problem", 2],
            ["a", "api_schema", 0],
            ["a", "api_path", 1],
            ["a", "emoji_single", 0],
            ["a", "emoji_group", 100],
        ]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(confirm_report, "TEST", Path(d)),
        ):
            Path(d, "groups.json").write_text(json.dumps(meta))
            parts, strata = confirm_report.categories(confirm_report.GROUP)
        total = sum(m.astype(int) for m, _ in strata)
        np.testing.assert_array_equal(total, np.ones(len(meta)))
        self.assertEqual(int(parts["math"].sum()), 3)
        self.assertEqual(sum(j.max() + 1 for _, j in strata), 6)
        for mask, indices in strata:
            if mask[0]:
                np.testing.assert_array_equal(indices, [0, 0, 1])

    def test_numeric_cli_replaces_earlier_rule(self):
        raw = b"012345678901234567"
        prior = {k: (6,) for k in try_preview.LABELS}
        with (
            patch.object(
                candidate,
                "filenames",
                return_value={"x": candidate.ROOT / "Cargo.toml"},
            ),
            patch.object(candidate, "build", return_value="placeholder"),
            patch.object(try_preview.audit_runner, "predict", return_value=(prior, [])),
            patch.object(candidate, "count", side_effect=[11, 10, 11]),
        ):
            data = try_preview.compare(22, raw, candidate=True)
        self.assertEqual(data["family"], "glm4")
        self.assertEqual(data["estimates"]["fast"], 11)
        self.assertEqual(data["estimates"]["balanced"], 10)
        self.assertEqual(data["estimates"]["incremental"], 11)
        self.assertNotIn(raw.decode(), json.dumps(data))


if __name__ == "__main__":
    unittest.main()
