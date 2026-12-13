"""Queries that should produce different answers even at the same absolute error."""

import unittest

from accuracy import (
    agreement,
    breakdown,
    diagnostic_summary,
    differences,
    observed_digest,
)


class AccuracyTests(unittest.TestCase):
    def test_relative_cutoff_uses_the_observed_count_and_includes_equality(self):
        rows = [(500, 499), (499, 500), (1002, 1000), (997, 999)]
        stats = agreement(rows)
        self.assertEqual(stats["within_one"], 2)
        self.assertEqual(stats["within_0_2_percent"], 2)
        self.assertEqual(stats["positive_observations"], 4)
        self.assertEqual(stats["matches"], 0)
        self.assertEqual(stats["signed_error"], 0)
        self.assertEqual(stats["wape"], 6 / 2998)
        self.assertAlmostEqual(
            stats["median_absolute_relative_error"], (1 / 500 + 2 / 999) / 2
        )
        # Crossing the threshold must not be hidden by floating point rounding.
        n = 2**55
        for observed in (500 * n - 1, 500 * n):
            score = agreement([(observed + n, observed)])
            self.assertEqual(score["within_0_2_percent"], int(observed == 500 * n))

    def test_empty_or_zero_references_have_no_relative_hit(self):
        for rows in [[], [(0, 0)], [(0, 0), (3, 0)]]:
            stats = agreement(rows)
            self.assertEqual(stats["matches"], int(bool(rows)))
            self.assertEqual(stats["within_0_2_percent"], 0)
            self.assertEqual(stats["positive_observations"], 0)
            self.assertIsNone(stats["wape"])
            self.assertIsNone(stats["median_absolute_relative_error"])
        mixed = agreement([(2, 0), (1000, 1000)])
        self.assertEqual(mixed["wape"], 0.002)
        self.assertEqual(mixed["positive_observations"], 1)
        self.assertEqual(mixed["within_0_2_percent"], 1)

    def test_count_types_and_signed_deltas_are_separate(self):
        for bad in [-1, 2.0, False, True, "200", None]:
            for pair in [(1, bad), (bad, 1)]:
                with self.assertRaises(ValueError):
                    agreement([pair])
        delta = differences([0, -3, 3])
        self.assertEqual(delta["max_under"], 3)
        self.assertNotIn("wape", delta)
        self.assertNotIn("within_0_2_percent", delta)

    def test_quality_is_not_inferred_from_equal_totals(self):
        stats = breakdown(
            [("estimate", 4, 4), ("exact", 510, 511), ("formula", 16, 16)]
        )
        self.assertEqual(stats["by_quality"]["exact"]["matches"], 0)
        self.assertEqual(stats["by_quality"]["estimate"]["matches"], 1)
        self.assertEqual(stats["by_observed_length"]["under_500"]["cases"], 2)
        self.assertEqual(
            stats["by_observed_length"]["at_least_500"]["within_0_2_percent"], 1
        )

    def test_probe_fingerprint_and_tails(self):
        self.assertEqual(
            observed_digest({"a": 1, "b": 2}), observed_digest({"b": 2, "a": 1})
        )
        self.assertNotEqual(
            observed_digest({"a": 1, "b": 2}), observed_digest({"b": 1, "a": 2})
        )
        self.assertEqual(agreement([(0, 1)] * 19 + [(100, 1)])["p95_absolute_error"], 1)
        records = diagnostic_summary(
            {"ko": [9, 12], "json-1": [5, 5]}, {"ko": 11, "json-1": 4}
        )
        self.assertEqual(records["p95_regressions"], ["multilingual and symbols"])
        self.assertEqual(records["summary"]["under_max"], 3)
        self.assertEqual(len(records["changes"]), 2)
