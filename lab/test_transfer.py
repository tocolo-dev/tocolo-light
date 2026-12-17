"""Synthetic tests of the experiment's decision and metric definitions."""

import unittest

import numpy as np
from transfer_report import distribution, fallback, thresholds


class Deciding(unittest.TestCase):
    def test_inclusive_edges(self):
        p = np.array([112, 113, 128, 129, 143, 144, 190])
        t = np.array([134, 134, 129, 128, 125, 128, 192])
        close, result = fallback(p, t, 128)
        np.testing.assert_array_equal(
            close, [False, True, True, True, True, False, False]
        )
        np.testing.assert_array_equal(result, [112, 134, 129, 128, 125, 144, 190])
        self.assertEqual(
            thresholds(t, p, 128),
            {
                "comparisons": 7,
                "true_over": 4,
                "fallbacks": 4,
                "before_false_accept": 3,
                "before_false_reject": 3,
                "false_accept": 1,
                "false_reject": 1,
                "worst_overrun": 6,
            },
        )

    def test_small_and_large_counts(self):
        truth = np.array([1, 19, 20, 80, 100, 500, 2000, 50000])
        got = np.array([1, 21, 21, 76, 95, 474, 1780, 52000])
        rows = distribution(truth, got)
        self.assertEqual(rows["comparisons"], 8)
        self.assertEqual(rows["count_20_plus"], 6)
        self.assertEqual(rows["within_one_under_20"], 50)
        self.assertEqual(rows["worst_under_20"], 2)
        self.assertEqual(rows["within_five_20_plus"], 66.6667)
        self.assertEqual(rows["under_by_over_ten_20_plus"], 16.6667)
        self.assertEqual(rows["by_minimum"]["2000"]["count"], 2)
        self.assertEqual(rows["by_minimum"]["20"]["within_five_pct"], 100)


if __name__ == "__main__":
    unittest.main()
