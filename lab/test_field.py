"""Regression checks for grouping, fit separation and amortization arithmetic."""

import unittest
from unittest.mock import patch

import field_report
import numpy as np
import preview
from splice_inputs import assembled
from splice_report import reuse_threshold


class Field(unittest.TestCase):
    def test_related_texts_are_resampled_together(self):
        parts, strata = field_report.fields(
            [
                ("a", "sql_context", 0),
                ("a", "pairs_de", 1),
                ("a", "programming_title", 0),
                ("a", "programming_text", 0),
                ("a", "sql_answer", 0),
                ("a", "pairs_ko", 1),
                ("a", "pairs_ko", 17),
                ("a", "sql_question", 0),
            ]
        )
        self.assertEqual(int(parts["pairs"].sum()), 3)
        self.assertEqual(int(parts["programming"].sum()), 2)
        self.assertEqual(int(parts["sql"].sum()), 3)
        np.testing.assert_array_equal(sum(m.astype(int) for m, _ in strata), np.ones(8))
        self.assertEqual(sum(v.max() + 1 for _, v in strata), 4)
        for mask, ids in strata:
            if mask[1]:
                np.testing.assert_array_equal(ids, [0, 0, 1])
            else:
                self.assertEqual(int(ids.max()), 0)

    def test_distinct_calibrations(self):
        for i in preview.EXACT:
            a = set(preview.filenames(i).values())
            b = set(preview.filenames(i, revised=True).values())
            self.assertFalse(a & b)
            self.assertNotEqual(
                preview.destination(i), preview.destination(i, revised=True)
            )
        with (
            patch.object(preview, "digest", return_value="incorrect"),
            self.assertRaisesRegex(ValueError, "Unexpected calibration"),
        ):
            preview.verify(0, revised=True)

    def test_pair_order(self):
        a = [f"a{i} " for i in range(64)]
        b = [f" b{i}" for i in range(64)]
        data = list(assembled([a, ["🌊"] * 4096, b]))
        self.assertEqual(data[64], "a0 🌊 b17")
        self.assertEqual(len(set(data)), 4096)

    def test_paid_preparation(self):
        self.assertEqual(reuse_threshold(151, 10, 80), 3)
        self.assertEqual(reuse_threshold(150, 10, 80), 2)
        self.assertIsNone(reuse_threshold(120, 90, 80))
        self.assertIsNone(reuse_threshold(100, 80, 80))
        self.assertEqual(reuse_threshold(70, 10, 80), 1)


if __name__ == "__main__":
    unittest.main()
