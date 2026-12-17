"""The ordinary Kimi encoder is reset by scalar position and run length."""

import unittest

from kimi_bridge import pieces


class KimiTest(unittest.TestCase):
    def test_runs(self):
        for symbol in (" ", "a", "\u3000", "\x1c", "👋"):
            for n in [1, 24999, 25000, 25001, 50000, 50001]:
                text = symbol * n
                chunks = list(pieces(text))
                self.assertEqual("".join(chunks), text)
                self.assertEqual(len(chunks), (n + 24999) // 25000)
                self.assertTrue(all(1 <= len(x) <= 25000 for x in chunks))
        self.assertEqual(list(pieces("")), [""])

    def test_transitions(self):
        text = " " * 20000 + "z" * 25000
        self.assertEqual(list(pieces(text)), [text])
        self.assertEqual(list(pieces(text + "z ")), [text, "z "])
        text = "a🌿" + " " * 25000
        self.assertEqual(list(pieces(text + "\t")), [text, "\t"])

    def test_window_is_independent(self):
        head = "🌍 " * 199998 + "界" * 4
        tail = "a" * 25000
        self.assertEqual(len(head), 400000)
        self.assertEqual(list(pieces(head + tail)), [head, tail])
        self.assertEqual(list(pieces(head + tail + "z")), [head, tail, "z"])


if __name__ == "__main__":
    unittest.main()
