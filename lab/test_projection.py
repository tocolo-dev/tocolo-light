"""Small checks for compressed neighbor selection and per-request margins."""

import unittest

import numpy as np
import policy_report
import projection_fit


class TestProjection(unittest.TestCase):
    def test_byte_order_and_capacity(self):
        x = np.arange(65536, dtype=np.uint32)
        left, right = x >> 8, x & 255
        for s, r, high in projection_fit.LAYOUTS.values():
            word = left | 0x12AB00 | (right << 24)
            k = projection_fit.address(word, s, r, high)
            if high:
                expected = ((word & 0xFFFFFF) >> s << r) + (right >> (8 - r))
            else:
                expected = (word >> s) & ((1 << (24 + r - s)) - 1)
            np.testing.assert_array_equal(k, expected)
            self.assertEqual(len(np.unique(k)), 1 << (8 - s + r))

    def test_collapsed_left_byte_unseen_and_seen(self):
        prior = np.arange(8, dtype=np.uint8)
        counts = np.array([0, 0, 0, 0, 0, 0, 1, 3])
        f = projection_fit.merge(prior, counts, 2)
        np.testing.assert_array_equal(f, [1.5, 6.75])
        np.testing.assert_array_equal(projection_fit.merge(prior, None, 0), prior)

    def test_suffix_folding(self):
        base = np.array([30, 40, 50.5, 60], np.float32)
        adjustment = np.array([-2, 0.5, 5], np.float32)
        keys = np.array([0, 5, 7])
        for high, expected in (
            (True, [0, 30, 40, 40, 50, 82, 60, 255]),
            (False, [0, 40, 50, 60, 30, 72, 50, 255]),
        ):
            encoded = projection_fit.encode(base, keys, adjustment, 1, high)
            self.assertEqual(list(encoded), expected)

    def test_sparse_rows_preserve_repeated_contexts_and_empty_phases(self):
        ids = np.array([1, 2, 1, 1], np.int32)
        ptr = np.array([0, 3, 3, 4], np.int32)
        w = np.array([2, 3, 4], np.float32)
        x = projection_fit.matrix(ids, ptr, w, 3)
        np.testing.assert_array_equal(x.toarray(), [[0, 4, 2], [0, 0, 0], [0, 4, 0]])
        np.testing.assert_array_equal(ids, [1, 2, 1, 1])
        np.testing.assert_array_equal(ptr, [0, 3, 3, 4])


class TestMargins(unittest.TestCase):
    def test_allowance_uses_estimated_tokens_and_rounds_up(self):
        y = np.array([[1, 2, 19, 20, 23, 101]])
        p = {"model": np.array([[1, 1, 21, 18, 20, 100]])}
        result = policy_report.headroom(y, p)
        self.assertEqual(result["short"]["counts"], 3)
        self.assertEqual(
            list(result["short"]["misses"]["model"].values()), [1, 0, 0, 0, 0]
        )
        self.assertEqual(
            list(result["other"]["misses"]["model"].values()), [3, 2, 1, 0, 0]
        )


if __name__ == "__main__":
    unittest.main()
