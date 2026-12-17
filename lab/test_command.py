"""Synthetic normalization and data separation checks. No source downloads."""

import unicodedata as ud
import unittest

from command_benchmark import NFC
from command_pieces import NFC as FIT_NFC
from command_pieces import forms, variants


class Accents(unittest.TestCase):
    def test_order_and_partial_composition(self):
        self.assertEqual(NFC, FIT_NFC)
        forms_one = forms("ộ")
        self.assertIn("ô\u0323", forms_one)
        self.assertIn("ọ\u0302", forms_one)
        self.assertIn("o\u0323\u0302", forms_one)
        for source in ("ệ", "ấ", "ώ", "ñ", "ẹ", "î", "Ż", "☕", "i", "Ａ"):
            for seq in forms(source):
                self.assertEqual(ud.normalize("NFC", seq), source)

    def test_preserves_incomplete_scalars(self):
        raw = b"\x81" + "é!".encode() + b"\xe2"
        got = variants({raw, b"raw"})
        self.assertIn(b"\x81e\xcc\x81!\xe2", got)
        self.assertTrue(all(b.startswith(b"\x81") and b.endswith(b"\xe2") for b in got))

    def test_determinism_and_limits(self):
        source = {"ñộ".encode(), "ê".encode(), b"raw", b"e\xcc\x82", "é".encode() * 32}
        added = variants(source)
        self.assertEqual(added, sorted(set(added)))
        self.assertEqual(added, variants(sorted(source, reverse=True)))
        self.assertTrue(source.isdisjoint(added))
        self.assertIn("n\u0303ô\u0323".encode(), added)
        self.assertTrue(all(2 <= len(piece) <= 64 for piece in added))
        for b in added:
            self.assertIn(ud.normalize("NFC", b.decode()).encode(), source)


if __name__ == "__main__":
    unittest.main()
