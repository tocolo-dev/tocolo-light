"""Exercise blending arithmetic, exclusion and the definitions of comparison errors."""

import unittest

import numpy as np
from audit_runner import scores
from route_fit import SCALE, coefficients, combine


class RouteTest(unittest.TestCase):
    def test_withhold(self):
        totals = np.array([[4, 8, 7], [12, 4, 6], [5, 1, 2], [1, 9, 7]])
        with self.assertRaises(AssertionError):
            coefficients(totals, 2, (0, 1, 2))
        near, fitted = coefficients(totals, 2, (0, 1))
        self.assertEqual(near, 1)
        self.assertEqual(fitted, {0: SCALE // 4, 1: SCALE * 3 // 4})

    def test_scaling_and_saturation(self):
        tri = {1: np.array([0, 32, 64, 96, 192, 255], "u1")}
        np.testing.assert_array_equal(combine(tri, {1: SCALE}, 64), tri[1])
        np.testing.assert_array_equal(
            combine(tri, {1: 2 * SCALE}, 64), [0, 0, 64, 128, 255, 255]
        )
        signed = {2: np.array([-128, -65, -3, 0, 4, 127], "i1")}
        np.testing.assert_array_equal(
            combine(signed, {2: SCALE // 2}, 0), [-64, -32, -1, 0, 2, 64]
        )
        np.testing.assert_array_equal(
            combine(signed, {2: SCALE * 2}, 0), [-128, -128, -6, 0, 8, 127]
        )
        x, y = [123, 19, -120], [-123, 3, 120]
        a = {0: np.array(x, "i1"), 2: np.array(y, "i1")}
        np.testing.assert_array_equal(
            combine(a, {0: SCALE // 2, 2: SCALE // 2}, 0), [0, 11, 0]
        )

    def test_counts(self):
        out = scores([22, 39, 6], [20, 40, 7])
        self.assertEqual(out["wape"], round(400 / 67, 4))
        self.assertEqual(out["bias"], 0)
        self.assertEqual(out["within_five_pct_20_plus"], 50.0)
        self.assertIsNone(scores([1], [2])["within_five_pct_20_plus"])


if __name__ == "__main__":
    unittest.main()
