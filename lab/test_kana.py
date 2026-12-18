"""Unit checks for script routing and minimum-cost intervals."""

import unittest

import numpy as np
from kana_benchmark import pieces, starts
from kana_fit import ALPHABET, LOW, decode, encode, pack, useful
from kana_overlap import novel
from kana_report import literal


class TestKana(unittest.TestCase):
    def test_novel_four_needs_a_full_window_and_tests_every_offset(self):
        old = np.array([encode("明日は雨")], dtype=np.uint64)
        np.testing.assert_array_equal(
            novel(
                [
                    "明日は",
                    "明日Xは雨",
                    "晴れです",
                    "あ明日は雨だ",
                    "今日は晴れX明日は雨",
                ],
                old,
            ),
            [False, False, True, False, False],
        )

    def test_alphabet_roundtrip(self):
        self.assertLessEqual(len(ALPHABET), LOW)
        for i, c in enumerate(ALPHABET, 1):
            self.assertEqual(encode(c), i)
            self.assertEqual(len(c.encode()), 3)
        for word in ("明日は", "私です。", "コーヒー", "ｶﾀｶﾅ", "漢字"):
            self.assertEqual(decode(encode(word)), word)

    def test_missing_mark_and_wrong_script(self):
        self.assertFalse(starts("😀😁😀"))
        self.assertFalse(starts("abc"))
        self.assertEqual(pieces("。『？"), [])
        self.assertEqual(pieces("A今日は"), [("A", True), ("今日は", False)])
        self.assertEqual(pieces("かな𐐁"), [])
        self.assertEqual(pieces("漢字ーーーーマ"), [])
        self.assertEqual(
            pieces("明日abcdです"), [("明日", False), ("abcd", True), ("です", False)]
        )
        self.assertEqual(pieces("☀️犬🐾"), [])

    def test_literal_cover_and_overlap(self):
        cost = {c: 1 for c in "忘れ物です"}
        words = {"忘れ": 1, "れ物": 1, "です": 1, "忘れ物": 2}
        self.assertEqual(literal("忘れ物です", cost, words, 2), 3)
        self.assertEqual(literal("忘れ物です", cost, words, 4), 2)
        self.assertEqual(literal("忘れ物です", cost, {}, 4), 5)

    def test_only_positive_marginal_discounts_are_kept(self):
        terms = {
            "あい": 1,
            "うえ": 1,
            "あいう": 1,
            "あいうえ": 2,
            "いうえお": 2,
            "いえうえ": 2,
        }
        prices = {encode(k): v for k, v in terms.items()}
        self.assertEqual(
            {decode(k): v for k, _, v in useful(prices)},
            {"あい": 1, "うえ": 1, "いうえお": 1, "いえうえ": 1},
        )

    def test_hash_conflict_preserves_higher_priority_exact_key(self):
        table = {}
        for n in range(41000):
            high, low = divmod(n, len(ALPHABET))
            k = ((encode("あ") + high) << 15) | (1 + low)
            bucket = (k * 0x9E3779B97F4A7C15 % 2**64) >> 49
            if bucket in table:
                first = table[bucket]
                break
            table[bucket] = k
        else:
            self.fail("Expected at least one collision")
        entries = [(first, 2, 1), (k, 1, 1)]
        for order in (entries, entries[::-1]):
            data = pack(order, {first: 0, k: 1}, 15)
            values = np.frombuffer(data, "<u8")
            self.assertEqual(np.count_nonzero(values), 1)
            self.assertEqual(int(values[bucket]), k | (1 << 60))


if __name__ == "__main__":
    unittest.main()
