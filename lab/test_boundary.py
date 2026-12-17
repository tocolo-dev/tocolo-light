"""Synthetic tests for window alignment, span masks and the statistical model."""

import unittest

import numpy as np
from boundary_fit import (
    GROUPS,
    PAIR_COUNT,
    Model,
    features,
    hash32,
    pack_trigrams,
    prior,
    quantize,
    select,
    targets,
    windows,
)
from boundary_profiles import verify


class BoundaryTest(unittest.TestCase):
    def test_positions(self):
        # A single byte, a token split inside an emoji, and an odd-length
        # input followed by another text. No padding can become a boundary.
        texts = [b"x", "🐶".encode(), b"123", b"de", b"t"]
        sizes = np.array([1, 1, 3, 2, 1, 2, 1], dtype=np.uint8)
        tokens = np.array([1, 2, 2, 1, 1])
        for step in (1, 2):
            words, lengths, ptr = windows(texts, step)
            right, left = targets(lengths, ptr, tokens, sizes, step)
            for i, text in enumerate(texts):
                padded = b"\xff" + text + b"\xff\xff"
                expected = [
                    padded[j : j + 4] for j in range(0, len(text) - (step == 1), step)
                ]
                segment = slice(ptr[i], ptr[i + 1])
                self.assertEqual(
                    words[segment].astype("<u4").tobytes(), b"".join(expected)
                )
                first = 1 if step == 1 else left[segment].sum()
                self.assertEqual(first + right[segment].sum(), tokens[i])
            if step == 2:
                self.assertEqual(left.tolist(), [1, 1, 0, 1, 1, 1, 1])
                self.assertEqual(right.tolist(), [0, 1, 0, 0, 0, 0, 0])

    def test_unavailable_spans(self):
        y, n = np.array([2, 3]), np.array([3, 2])
        mask = np.array([1, 0, 1, 2, 2], dtype="u1")
        self.assertEqual(verify(mask, n, y).tolist(), [True, False])
        # Missing or partial spans must never be used as a training prior.
        for row in ([1, 0, 1, 2, 1], [1, 0, 0, 2, 2], [0, 1, 1, 2, 2], [1, 1, 1]):
            with self.assertRaises(ValueError):
                verify(np.array(row, dtype="u1"), n, y)

    def test_mutable_sparse_counts(self):
        texts = [b"abc" * 29, b"x", b"abcabc", b"z" * 17]
        words, n, ptr = windows(texts, 2)
        frozen = ptr.copy()
        x, keys, _, tri = features(words, ptr, Model(2, 12, both=True, triple=True))
        np.testing.assert_array_equal(ptr, frozen)
        np.testing.assert_array_equal(
            np.asarray(x.sum(axis=1)).ravel(), np.diff(ptr) * 6
        )
        np.testing.assert_array_equal(tri[keys[2]], words & 0xFFFFFF)
        labels = targets(n, ptr, n, np.ones(n.sum(), "u1"), 2)
        rates = prior(keys, labels, 4096, len(tri))
        self.assertEqual(x.shape[1], len(rates))
        self.assertTrue(np.all(np.isfinite(rates)))

    def test_tag_collision(self):
        # Distinct keys in one bucket. Only the more common one gets credit.
        keys = np.arange(4096, dtype=np.uint32)
        keys = keys[(hash32(keys) >> 28) == 1]
        a, b = keys[:2]
        self.assertEqual(select(np.array([a, b]), 4)[1], b)
        self.assertEqual(select(np.array([a, a, b]), 4)[1], a)

    def test_fixed_context_changes_only_the_trigram_residual(self):
        # Two occurrences of the first key and one of the second. Each
        # trigram estimate borrows three observations from the pair prior.
        pair = np.array([3, 3, 8])
        left = np.array([2, 2, 4])
        keys = (pair, left, np.array([0, 0, 1]), None, None)
        labels = (np.array([1, 0, 1]), np.array([1, 1, 0]))
        fixed = np.array([0.25, 0.5, -0.125])
        base = prior(keys, labels, 0, 2)
        adjusted = prior(keys, labels, 0, 2, known=fixed)
        np.testing.assert_array_equal(adjusted[:-2], base[:-2])
        np.testing.assert_allclose(
            adjusted[-2:] - base[-2:], [-0.75 / 5, 0.125 / 4], atol=1e-7
        )

    def test_trigram_order_and_signed_quantization(self):
        # The rates for ab and bc must be added in little-endian order.
        coeff = np.zeros(GROUPS + PAIR_COUNT + 2, dtype=np.float32)
        coeff[GROUPS + 0x0201] = 0.125
        coeff[GROUPS + 0x0302] = 0.25
        coeff[-2:] = [0.5, -0.0625]
        raw = quantize(coeff, None, np.array([0x030201]))
        packed = pack_trigrams(raw)
        self.assertEqual(len(packed), (1 << 24) + 1)
        self.assertEqual(packed[0x030201], 64 + 56)
        self.assertEqual(packed[0x030200], 64 + 16)
        self.assertEqual(packed[-1], 254)


if __name__ == "__main__":
    unittest.main()
