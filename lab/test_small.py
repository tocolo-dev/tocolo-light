"""Checks for the single-family export that do not need the calibration cache."""

import itertools
import random
import unittest

import small_package as pkg


class SmallPackage(unittest.TestCase):
    def test_subsets_and_names(self):
        for size in range(1, 5):
            for names in itertools.combinations(pkg.ALL, size):
                self.assertEqual(pkg.modes_for("+".join(reversed(names))), names)
        for invalid in ("", "fast+fast", "other", "balanced+", "selective+typo"):
            with self.assertRaises(ValueError):
                pkg.modes_for(invalid)

    def test_advertised_routes(self):
        seen = set()
        for family in pkg.FAMILIES:
            aliases = set(pkg.aliases(family).splitlines())
            self.assertIn(family, aliases)
            self.assertFalse(seen.intersection(aliases))
            seen.update(aliases)
        self.assertIn("gpt-5.5", seen)
        self.assertNotIn("unknown-family", seen)

    def test_packet_roundtrip(self):
        # Straddle literal and repeat packet boundaries and include byte wrap.
        rng = random.Random(64)
        lengths = (1, 2, 3, 126, 127, 128, 129, 130, 131, 257, 261)
        spans = b"".join(b"\xfe" * n + rng.randbytes(n) for n in lengths)
        data = spans + rng.randbytes(65536) + spans * 26 + bytes(131072)
        encoded = iter(pkg.packets(data))
        raw = bytearray()
        for tag in encoded:
            if tag >= 128:
                raw.extend([next(encoded)] * (tag - 125))
            else:
                raw.extend(itertools.islice(encoded, tag + 1))
        for i in range(65536, len(raw)):
            raw[i] = (raw[i] + raw[i - 65536]) % 256
        self.assertEqual(data, raw)

    def test_utf8_keys_and_document_padding(self):
        # Address every scalar length from every offset, including singletons.
        for example in itertools.product(
            ("a", "\0", "å", "中", "🤖", "\U0010ffff"), repeat=3
        ):
            s = b"\xff" + "".join(example).encode() + b"\xff"
            for i in range(len(s) - 2):
                state = 15
                for x in s[i : i + 3]:
                    state = pkg.step(state, x)
                self.assertTrue(state)
        for wrong in (b"A\x80x", b"\xc2AB", b"\x80\xf5B", b"\xf0\x80a"):
            state = 15
            for x in wrong:
                state = pkg.step(state, x)
            self.assertFalse(state)


if __name__ == "__main__":
    unittest.main()
