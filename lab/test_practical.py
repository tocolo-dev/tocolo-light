"""Checks for source-row resampling and within-family weighting."""

import unittest

import numpy as np
from practical_report import bootstrap, interval


class ClusterTest(unittest.TestCase):
    def test_proportional(self):
        # Two related rows always sum to a 10% miss for the first
        # family and a 20% miss for the second, despite differing lengths.
        truth = np.array([[2, 18, 6, 34], [700, 300, 900, 1100]])
        miss = np.array([[2, 0, 0, 4], [200, 0, 0, 400]])
        strata = [(np.ones(4, bool), np.array([0, 0, 1, 1]))]
        a, b, c = bootstrap(
            truth, [truth, truth + miss, truth - miss], strata, repeats=131
        )
        self.assertTrue(np.all(a == 0))
        self.assertEqual(interval(b), [15.0, 15.0])
        np.testing.assert_array_equal(b, c)

    def test_fixed_source_sizes(self):
        truth = np.array([[10, 10, 10]])
        miss = np.array([[1, 1, 10]])
        pair = np.array([True, True, False])
        strata = [(pair, np.array([0, 1])), (~pair, np.array([0]))]
        x, y = bootstrap(truth, [truth + miss, truth + 2 * miss], strata, repeats=53)
        self.assertEqual(interval(y - x), [40.0, 40.0])


if __name__ == "__main__":
    unittest.main()
