"""Check the independent rules used to audit repeated separators."""

import unittest

from guard_benchmark import possible, segment


class TestGuard(unittest.TestCase):
    def test_periods_and_misaligned_runs(self):
        for ch in ["\0", "-", "é", "文", "🦀"]:
            for pad in range(12):
                width = len(ch.encode())
                run = ch * ((12 + width - 1) // width)
                left = "字" + "z" * pad
                text = left + run + "後"
                self.assertTrue(possible(text.encode()))
                self.assertEqual(list(segment(text)), [left, run, "後"])

    def test_four_byte_period_is_only_a_hint(self):
        text = "字ab12ab12ab12後"
        self.assertTrue(possible(text.encode()))
        self.assertEqual(list(segment(text)), [text])

    def test_only_nonempty_whole_scalars(self):
        self.assertEqual(list(segment("")), [])
        self.assertEqual(list(segment("😌" * 2)), ["😌" * 2])
        self.assertEqual(list(segment("a" * 4 + "b" * 11)), ["a" * 4 + "b" * 11])
        self.assertEqual(
            list(segment("  " + "😌" * 3 + "一" * 4)), ["  ", "😌" * 3, "一" * 4]
        )

    def test_cheap_rejections(self):
        for s in ("", "文-" * 2, "-" * 1024, "文" * 1366, "x文--------------------y"):
            self.assertFalse(possible(s.encode()))
        self.assertTrue(possible(("文" * 1365).encode()))


if __name__ == "__main__":
    unittest.main()
