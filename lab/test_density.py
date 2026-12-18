"""Check the training representation and all sample boundaries."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
from density_audit import div, spans
from density_fit import design, pairing, quantize, response, windows


class TestDensity(unittest.TestCase):
    def test_real_neighbors(self):
        a = bytes(range(67))
        b = bytes(range(55, 97))
        items = windows([a, b"yes", b"x", b, b"a" * 18])
        self.assertEqual(
            [v.tobytes() for v in items],
            [a[1:19], a[17:35], a[33:51], a[49:67], b[1:19], b[17:35]],
        )

    def test_contrasts_never_cross_text_boundaries(self):
        texts = [b"." * (n * 16 + 3) for n in (1, 0, 4, 3, 2, 0)]
        order = pairing(texts)
        np.testing.assert_array_equal(order, [0, 3, 4, 1, 2, 6, 7, 5, 9, 8])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(windows(texts))))
        self.assertEqual(len(pairing([b"a", b""])), 0)

    def test_repeat_has_its_own_score(self):
        blocks = windows([b"0" + bytes([0, 0, 1, 1, 3, 3, 5, 5, 9]) + b" " * 20])
        rates = design(blocks)
        self.assertEqual(rates.shape, (1, 48))
        self.assertEqual(rates[0, 32], 4)
        self.assertEqual(rates[0, 34], 7)
        self.assertEqual(rates[0, 2], 1)
        self.assertEqual(rates[0, 16:32].sum(), 5)

    def test_target_matches_bytewise_word_construction(self):
        row = bytes(range(36))
        x = windows([row])
        base = np.zeros(1 << 24, dtype="u1")
        patch_price = np.zeros(1 << 20, dtype="i1")
        for k in range(1, 33, 2):
            word = int.from_bytes(row[k : k + 4], "little")
            base[word & 0xFFFFFF] = k + 64
            patch_price[(word * 0x9E3779B9 % 2**32) // 4096] = -k
        with patch("density_fit.fixed", return_value=(base, patch_price)):
            actual = response(x, [0])
        np.testing.assert_array_equal(actual, [[-64], [-192]])

    def test_integer_bounds(self):
        gram = 4 * np.eye(48, dtype=np.int64)
        target = np.array([1024, -1024, 0, 4] * 12, dtype=np.int64)
        q = quantize(gram, target)
        np.testing.assert_array_equal(q, [63, -63, 0, 1] * 8 + [127, -127, 0, 1] * 4)
        small = quantize(gram[:16, :16], target[:16])
        np.testing.assert_array_equal(small, [127, -127, 0, 1] * 4)

    def test_phases_are_disjoint_for_every_budget(self):
        for width in (16, 64):
            for cap in (512, 1024, 2048, 4096):
                for total in (cap // 2 + 1, cap // 2 + 3, cap, 928384, 2**61 - 100):
                    sample = spans(total, cap, width)
                    self.assertEqual(len(sample) * width, cap)
                    self.assertTrue(
                        all(
                            x % 2 == 0 and x >= 2 and x + width <= 2 + 2 * total
                            for x in sample
                        )
                    )
                    self.assertTrue(
                        all(a + width <= b for a, b in itertools.pairwise(sample))
                    )

    def test_signed_division(self):
        self.assertEqual(div(-392, 16), -24)
        self.assertEqual(div(393, 16), 24)
        self.assertEqual(div(-3, 32), 0)


if __name__ == "__main__":
    unittest.main()
