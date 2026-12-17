"""Check budget boundaries independently from the vectorized audit."""

import unittest
from fractions import Fraction

import numpy as np
from budget_benchmark import LIMITS, WIDTHS, timed
from budget_report import band, mistakes


class TestBudget(unittest.TestCase):
    def test_integer_edges_are_inclusive(self):
        for limit in (1, 10, 128, 512, 8192):
            for pct in WIDTHS:
                distance = limit * pct // 100
                z = np.array(
                    [
                        max(0, limit - distance - 1),
                        limit - distance,
                        limit,
                        limit + distance,
                        limit + distance + 1,
                    ]
                )
                expected = [
                    bool(
                        pct
                        and Fraction(abs(int(n) - limit), limit) <= Fraction(pct, 100)
                    )
                    for n in z
                ]
                np.testing.assert_array_equal(band(z, limit, pct), expected)

    def test_exact_values_fit_and_no_retry_means_no_retry(self):
        y = np.array([[99, 100, 101, 120, 300], [20, 100, 100, 200, 300]])
        z = np.array([[101, 100, 100, 90, 89], [111, 110, 90, 300, 100]])
        bare = mistakes(y, z, 100, 0)
        self.assertEqual(bare["retried"], 0)
        self.assertEqual(bare["wrong_by_family"], [4, 3])
        self.assertEqual(bare["accepted_too_large"], 4)
        self.assertEqual(bare["rejected_fits"], 3)
        retry = mistakes(y, z, 100, 10)
        self.assertEqual(retry["retried"], 7)
        self.assertEqual(retry["wrong"], 2)
        self.assertEqual(retry["worst_excess"], 200)
        self.assertEqual(retry["wrong_near"], 0)
        self.assertEqual(retry["wrong_by_family"], [1, 1])

    def test_distant_misses_can_survive_a_wide_band(self):
        y = np.arange(256, dtype=np.int64).reshape(4, 64)
        z = 255 - y
        for pct in WIDTHS:
            counts = mistakes(y, z, 128, pct)
            retry = (128 * pct // 100) * 2 + 1 if pct else 0
            self.assertEqual(counts["retried"], retry)
            self.assertGreaterEqual(counts["wrong"], 200)
            self.assertEqual(
                counts["wrong"], counts["accepted_too_large"] + counts["rejected_fits"]
            )

    def test_timing_keys_are_unambiguous(self):
        for g in LIMITS:
            rows = timed(g)
            self.assertEqual(len(rows), len(set(rows)))
            self.assertEqual(rows[-1], "regular")
            self.assertEqual(len(rows), 11)


if __name__ == "__main__":
    unittest.main()
