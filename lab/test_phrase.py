"""Validation for the independent short phrase calculations."""

import unittest

import numpy as np
import phrase_pack
from phrase_benchmark import eligible, first_probe, segments, short_candidate
from phrase_fit import MASK, features, han, pack, solve, unpack
from phrase_overlap import matching


class TestPhrases(unittest.TestCase):
    def test_full_input_inside_longer_training_text(self):
        candidates = ["今", "今天", "今天有空", "a b", "丙丁"]
        self.assertEqual(
            matching(["问今天有空吗", "A\tb", "甲丙", "丁乙"], candidates), {0, 1, 2, 3}
        )

    def test_shorter_matches_make_some_longer_entries_redundant(self):
        costs = {pack(s): 1 for s in ("一二", "三四", "四五")}
        words = {"一二三": 1, "一二三四": 2, "三四五": 2, "二三四五": 2, "一二三五": 2}
        extra = phrase_pack.extensions(words, costs, pack)
        self.assertEqual(
            dict(extra),
            {pack("四五"): [(pack("三"), 2)], pack("三五"): [(pack("一二"), 2)]},
        )

    def test_folded_model_keeps_exactly_one_total_discount(self):
        src = np.arange(48, dtype=np.int32).reshape(3, 16)
        data = phrase_pack.folded(src)
        np.testing.assert_array_equal(data[:, 3], src[:, [3, 12, 13, 14]].sum(axis=1))
        self.assertFalse(data[:, [2, 4, 12, 13, 14]].any())
        np.testing.assert_array_equal(data[:, 15], src[:, 15])

    def test_collision_requires_slow_fallback(self):
        by_slot = {}
        for cp in range(0x4E00, 0xA000):
            word = "你" + chr(cp)
            h = (pack(word) * 0x9E3779B9) & 0xFFFFFFFF
            slot = h >> 15
            if slot in by_slot:
                break
            by_slot[slot] = word
        else:
            # Adjacent suffixes are well distributed. Vary the leading
            # character too when these alone occupy distinct slots.
            for cp in range(0x4E00, 0xA000):
                word = chr(cp) + "他"
                h = (pack(word) * 0x9E3779B9) & 0xFFFFFFFF
                slot = h >> 15
                if slot in by_slot and word != by_slot[slot]:
                    break
            else:
                self.fail("Expected a collision")
        data = bytes(han.SYMBOLS * 2 + han.SLOTS**2 // 8)
        first = by_slot[slot]
        keys = np.asarray(sorted([pack(first), pack(word)]), dtype=np.uint64)
        book = phrase_pack.table(
            data, {first: 1, word: 2}, pack, keys, np.array([2, 3])
        )
        entry = int.from_bytes(book[8 * slot : 8 * slot + 8], "little")
        self.assertTrue(entry & phrase_pack.COLLISION)
        self.assertEqual(
            entry & phrase_pack.TAG, (int(keys[1]) * 0x9E3779B9) & phrase_pack.TAG
        )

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

    def test_short_route_rejects_kana_and_limits_runs(self):
        self.assertTrue(short_candidate("一二"))
        self.assertTrue(short_candidate("一二----"))
        self.assertFalse(short_candidate("一二---"))
        self.assertFalse(short_candidate("一----"))
        self.assertFalse(short_candidate("こんにちは一二三四五六七"))
        self.assertFalse(short_candidate("一二三四-----ｳ"))
        self.assertFalse(short_candidate("壱一二三ア"))
        self.assertFalse(short_candidate("一二" * 700))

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
