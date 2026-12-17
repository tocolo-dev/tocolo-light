"""Check alignment and integer rates using small examples without any corpus."""

import unittest

import numpy as np
from boundary_fit import GROUPS, PAIR_COUNT, windows
from stride_fit import design, pack, prior, starts


class StrideTest(unittest.TestCase):
    def test_padded_groups(self):
        texts = [b"x", b"yz", "🦊".encode(), b"abcdef", b"abxyz"]
        words, lengths, ptr = windows(texts, 3)
        starts0 = [[1], [1, 0], [1, 1, 0, 0], [1, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1]]
        flat = [value for row in starts0 for value in row]
        mask = np.asarray([*flat, 0], dtype=np.float32)
        labels = starts(mask, lengths, ptr)
        for i, (t, actual) in enumerate(zip(texts, starts0, strict=True)):
            rng = slice(ptr[i], ptr[i + 1])
            padded = t + b"\xff" * (-len(t) % 3)
            expected = [
                int.from_bytes(padded[j : j + 3], "little") for j in range(0, len(t), 3)
            ]
            self.assertEqual((words[rng] >> 8).tolist(), expected)
            counts = np.stack(labels, axis=1)[rng].ravel().tolist()
            self.assertEqual(counts, actual + [0] * (-len(t) % 3))

    def test_duplicate_windows_and_unseen_triples(self):
        texts = [b"abc" * 98, b"aa", b"abcd"]
        words, n, ptr = windows(texts, 3)
        mat, keys, triples = design(words >> 8, ptr)
        self.assertEqual(np.diff(ptr).tolist(), [98, 1, 2])
        np.testing.assert_array_equal(
            np.asarray(mat.sum(axis=1)).ravel(), 7 * np.diff(ptr)
        )
        labels = starts(np.ones(n.sum() + 1, np.float32), n, ptr)
        coef = prior(keys, labels, len(triples))
        self.assertEqual(len(coef), mat.shape[1])
        self.assertTrue(np.all(np.isfinite(coef)))

    def test_materialized_lookups(self):
        # Each stored rate includes the first byte, both pairs and an
        # optional triple correction. Unseen triples inherit the prefix costs.
        coeff = np.zeros(GROUPS + 256 + PAIR_COUNT + 1, np.float32)
        coeff[GROUPS + 1] = 0.25
        coeff[GROUPS + 256 + 0x0201] = 0.125
        coeff[GROUPS + 256 + 0x0302] = 0.5
        coeff[-1] = -0.125
        table = pack(coeff, np.array([0x030201], np.uint32))
        self.assertEqual(len(table), 1 << 24)
        self.assertEqual(table[0x030201], 64 + 48)
        self.assertEqual(table[0x550201], 64 + 24)
        self.assertEqual(table[0x03020F], 64 + 32)


if __name__ == "__main__":
    unittest.main()
