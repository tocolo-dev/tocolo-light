"""Check pair placement, pruning, run eligibility, and source separation."""

import random
import unittest

from kana_report import literal
from lexicon_benchmark import join_spaces, pieces
from lexicon_fit import ALPHABET, RANK, essential, layout, pack, phrases, serialize
from lexicon_inputs import chosen
from lexicon_overlap import COMMANDS, shared_ids
from lexicon_report import unpack


class TestLexicon(unittest.TestCase):
    def test_spacing_and_extra_probes(self):
        self.assertEqual(
            join_spaces(pieces("한국어 x 한글")),
            [("한국어", False), (" x", True), (" 한글", False)],
        )
        self.assertEqual(
            join_spaces(pieces("今日A Bです")),
            [("今日", False), ("A B", True), ("です", False)],
        )
        self.assertEqual(pieces("韓國test"), [])
        self.assertEqual(pieces("韓國test", True), [("韓國", False), ("test", True)])
        self.assertEqual(pieces("a漢X国b"), [])
        self.assertTrue(pieces("a漢X国b", True))

    def test_translations_exclude_one_unavailable_source(self):
        groups = [("raw", g, n) for n in (1, 2) for g in COMMANDS]
        groups.append(("raw", "related_ko", 2))
        self.assertEqual(
            shared_ids(groups, [True, False, True, True, True, True, True]).tolist(),
            [False, False, False, True, True, True, False],
        )

    def test_skip_entire_used_ids(self):
        keys = list(range(14000))
        old = set(random.Random("command-source-train").sample(keys, 1536))
        select = chosen(keys)
        self.assertEqual(len(set(select)), 4096)
        self.assertFalse(old.intersection(select))
        self.assertEqual(select, chosen(reversed(keys)))

    def test_limits_and_support(self):
        self.assertLessEqual(len(ALPHABET), 32767)
        self.assertEqual(max(RANK.values()), len(ALPHABET))
        self.assertEqual(pieces("한글"), [("한글", False)])
        self.assertEqual(
            pieces("한국어 x 한글"), [("한국어 ", False), ("x", True), (" 한글", False)]
        )
        self.assertEqual(pieces("a日本b"), [("a", True), ("日本", False), ("b", True)])
        self.assertEqual(pieces("あA🌎"), [])
        self.assertEqual(pieces("一一一一"), [])
        self.assertEqual(pieces("🐕안녕🐕"), [])
        self.assertEqual(pieces("   "), [])
        self.assertEqual(pieces("一a二" * 600), [])
        self.assertIn("한국어", set(phrases("a한국어")))
        self.assertNotIn("昨日", set(phrases("昨日は")))
        self.assertEqual(serialize(["一", " 一"]), b" \xe4\xb8\x80\x00\xe4\xb8\x80\x00")

    def test_retry_a_crowded_index(self):
        rows = [(a, b) for a in range(1, 5) for b in range(1, 6)]
        self.assertIsNone(layout(rows, 4))
        shifts = layout(rows, 5)
        self.assertEqual(len({(a + shifts[b]) % 32 for a, b in rows}), len(rows))

    def test_real_slots_include_every_prefix_length(self):
        key = "一二三四五六七八九十"
        prices = {key[-n:]: n - 1 for n in range(2, 11)}
        prices.update(
            {
                " 한": 1,
                "한국": 1,
                "한국어": 2,
                "안녕": 1,
                "ぁ一": 1,
                "あ一": 1,
                "アン": 1,
            }
        )
        data = pack(prices)
        self.assertEqual(unpack(data), prices)
        self.assertEqual(data, pack(dict(reversed(list(prices.items())))))
        self.assertEqual(unpack(pack({})), {})

    def test_no_redundant_discount_is_needed(self):
        rng = random.Random(4121)
        symbols = "こんにちは世界한글"
        singles = dict.fromkeys(symbols, 1)
        terms = {}
        texts = ["".join(rng.choices(symbols, k=50)) for _ in range(30)]
        for s in texts:
            for n in range(2, 11):
                for start in range(len(s) - n + 1):
                    if rng.random() < 0.25:
                        terms[s[start : start + n]] = rng.randrange(1, n)
        kept = unpack(pack(essential(terms)))
        self.assertLess(len(kept), len(terms))
        for width in (2, 4, 10):
            for s in texts:
                self.assertEqual(
                    literal(s, singles, terms, width), literal(s, singles, kept, width)
                )


if __name__ == "__main__":
    unittest.main()
