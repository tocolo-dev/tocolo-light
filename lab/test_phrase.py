"""Validation for the independent short phrase calculations."""

import unittest

import numpy as np
from phrase_benchmark import eligible, first_probe, segments
from phrase_fit import MASK, features, han, pack, solve, unpack


class TestPhrases(unittest.TestCase):
    def test_identity(self):
        for s in ("一二", "一句话", "汉字短语", "龥\u9fff\u4e00龥"):
            self.assertLessEqual(pack(s), MASK)
            self.assertEqual(unpack(pack(s)), s)
        self.assertNotEqual(pack("一二"), pack("一一二"))

    def test_fallback_and_probe(self):
        self.assertTrue(first_probe("🌾你好🌿"))
        self.assertTrue(first_probe("你好——"))
        self.assertTrue(eligible("你好！") is False)
        self.assertTrue(eligible("你好吗？"))
        for text in ("x", "咦", "🌾🌳", "9" * 10, "字" * 1366):
            self.assertFalse(first_probe(text))

    def test_repeated_fragments_and_model_context(self):
        s = "五六----一二三四。🪴🪴🪴🪴回答"
        parts = list(segments(s))
        self.assertEqual(
            parts,
            [
                ("五六", False),
                ("----", True),
                ("一二三四。", False),
                ("🪴🪴🪴🪴", True),
                ("回答", False),
            ],
        )
        self.assertEqual("".join(k for k, _ in parts), s)
        self.assertEqual(list(segments("0000    ")), [("0000", True), ("    ", True)])
        self.assertEqual(list(segments("")), [])

    def test_independent_overlapping_matches(self):
        model = (
            bytes(han.SYMBOLS * 2 + han.SLOTS**2 // 8),
            {"。": 1},
            {"一二": 1, "二三": 1, "三四": 1, "一二三": 2, "一二三四": 3},
        )
        self.assertEqual(features("一二三四", model)[12:], [2, 0, 1, 0])
        self.assertEqual(features("一二三。四", model)[12:], [1, 1, 0, 1])
        self.assertEqual(features("一。二。三。四", model)[12:], [0, 0, 0, 3])
        self.assertIsNone(features("物語です", model))

    def test_width_restriction_excludes_longer_rewards(self):
        x = np.arange(320).reshape(20, 16) % 7
        counts = np.arange(20) + 8
        for n in (2, 3):
            expected = solve(x, counts, n)
            z = x.copy()
            z[:, n + 11 : 15] = 0
            np.testing.assert_array_equal(expected, solve(z, counts, n))


if __name__ == "__main__":
    unittest.main()
