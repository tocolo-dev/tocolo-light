"""Small source-free checks for context assembly and the Han pair fit."""

import unittest

import four_fit
import han_fit
import numpy as np
import quad_fit


class TestFourByteContext(unittest.TestCase):
    def test_sentinels_and_alignment(self):
        texts = []
        for n in range(1, 80):
            raw = bytes((j * 37 + n) % 254 for j in range(n))
            texts.extend((raw, "汉字聞こえ".encode(), b"a"))
        words, _, ptr = four_fit.blocks(texts)
        wide = quad_fit.contexts(words, ptr)
        for s, i, j in zip(texts, ptr[:-1], ptr[1:], strict=True):
            padded = b"\xff" + s + b"\xff" * 4
            expected = [
                int.from_bytes(padded[k : k + 6], "little") for k in range(0, len(s), 4)
            ]
            self.assertEqual(wide[i:j].tolist(), expected)

    def test_repetitions_do_not_include_neighbors_from_another_row(self):
        raw = [b"1234", b"1234", b"12345678", "红".encode()]
        words, _, ptr = four_fit.blocks(raw)
        wide = quad_fit.contexts(words, ptr)
        self.assertEqual(wide[0], wide[1])
        self.assertNotEqual(wide[0], wide[2])
        self.assertEqual(int(wide[3]).to_bytes(6, "little"), b"45678\xff")


class TestHanFit(unittest.TestCase):
    def test_adjacent_and_disjoint_hits(self):
        h = han_fit
        data = bytearray(h.SYMBOLS * 2 + h.SLOTS * h.SLOTS // 8)
        for c, rank in (("春", 1), ("夏", 2), ("秋", 3), ("冬", 4), ("雪", 4096)):
            pos = 2 * (ord(c) - 0x4E00)
            data[pos : pos + 2] = rank.to_bytes(2, "little")
        for a, b in ((1, 2), (2, 3), (3, 4), (4, 1)):
            idx, shift = divmod(a * h.SLOTS + b, 8)
            data[h.SYMBOLS * 2 + idx] |= 1 << shift
        self.assertEqual(h.recount("春夏秋冬春夏秋冬", data)[:6], [8, 0, 7, 4, 6, 1])
        self.assertEqual(
            h.recount("春夏A秋冬!雪 4。🌱", data), [5, 1, 2, 2, 0, 3, 1, 1, 1, 1, 1, 1]
        )

    def test_fixed_point_and_ablation(self):
        rng = np.random.default_rng(3397)
        x = rng.integers(1, 50, (3000, han_fit.FIELDS))
        y = x[:, 0] + x[:, 1] + x[:, 5] + x[:, 8] + x[:, 10] - x[:, 3]
        y[0] += 1000
        weights = han_fit.solve(x, y, True)
        self.assertEqual(weights.dtype, np.dtype("<i2"))
        self.assertLess(abs(weights[3] / han_fit.SCALE + 1), 0.02)
        self.assertFalse(han_fit.solve(x, y, False)[2:5].any())


if __name__ == "__main__":
    unittest.main()
