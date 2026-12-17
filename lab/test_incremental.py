"""Synthetic validation for UTF-8 appends and JavaScript window cuts."""

import unittest

from staged_benchmark import sample
from stream_benchmark import split


class Boundaries(unittest.TestCase):
    def test_utf8_chunks(self):
        raw = ("क🍐x\0Ä — 7.\n" * 52) + "z"
        for n in (1, 2, 3, 4, 16, 64, 79, 128, 4096):
            parts = list(split(raw, n))
            self.assertEqual(raw, "".join(parts))
            self.assertTrue(all(0 < len(p.encode()) <= n + 3 for p in parts))
            self.assertTrue(all(len(p.encode()) >= n for p in parts[:-1]))
            if n == 1:
                self.assertEqual(list(raw), parts)
        self.assertEqual([], list(split("", 3)))

    def test_windows_exclude_partial_surrogates(self):
        for units in (512, 1024, 2048, 4096):
            for s in ("🚀" * 9000, "☕🚀a" * 2492, "字" * 8211, "x🌙" * 2902):
                result, kept, length = sample(s, units)
                self.assertEqual(length, len(s.encode("utf-16-le")) // 2)
                self.assertEqual(kept, len(result.encode("utf-16-le")) // 2)
                self.assertTrue(units - units // 64 <= kept <= units)
                self.assertTrue(set(result) <= set(s))
            text = "🚀" * 4096
            self.assertEqual(sample(text, units), (text, 8192, 8192))


if __name__ == "__main__":
    unittest.main()
