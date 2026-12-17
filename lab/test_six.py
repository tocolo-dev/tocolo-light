"""Independent checks for both alignments and the compact six-byte lookup."""

import unittest

import numpy as np
from boundary_fit import windows
from delta_fit import base_rates, sums
from language_fit import phases
from six_fit import contexts, hash6, index


class LongerContext(unittest.TestCase):
    def test_padding(self):
        for group in (
            [b"q"],
            [b"a", b"b"],
            [s.encode() for s in ("à", "😅", "\0", "bar", "foo", "aé?x", "क्ष")],
            [b"-" * n for n in range(1, 66)],
        ):
            words, n, ptr = phases(group)
            actual = contexts(group, n, ptr)
            np.testing.assert_array_equal((actual >> 8).astype(np.uint32), words)
            expected = []
            for odd in [0, 1]:
                for s in group:
                    padded = b"\xff" * 2 + s + b"\xff" * 3
                    for i in range(odd, len(s), 2):
                        expected.append(int.from_bytes(padded[i : i + 6], "little"))
            self.assertEqual(actual.tolist(), expected)

            words, n, ptr = windows(group, 3)
            long = contexts(group, n, ptr, 3)
            np.testing.assert_array_equal(long.astype(np.uint32), words)
            expected = []
            for s in group:
                padded = b"\xff" + s + b"\xff" * 4
                for i in range(0, len(s), 3):
                    expected.append(int.from_bytes(padded[i : i + 6], "little"))
            self.assertEqual(long.tolist(), expected)

    def test_frozen_costs(self):
        sample = bytearray((1 << 24) + (1 << 20))
        for i in (1, 55, 12, 13982):
            sample[i] = 101
            sample[(1 << 24) + (((i * 2654435769) & 0xFFFFFFFF) >> 12)] = 253
        costs = base_rates(sample, np.array([1, 55, 12, 13982], dtype=np.uint32))
        np.testing.assert_array_equal(costs, [31 / 64] * 4)
        self.assertEqual(
            sums(costs, np.array([0, 1, 1, 3, 4, 4])).tolist(),
            [31 / 64, 0, 62 / 64, 31 / 64, 0],
        )

    def test_collisions(self):
        words = []
        for i in range(130):
            for _ in range(1 + i % 3):
                words.append(i * 1215113)
        x = np.array(words, np.uint64)
        slots = 64

        def h(v):
            return (v * 11400714819323198485) & ((1 << 64) - 1)

        self.assertEqual(hash6(x).tolist(), [h(v) for v in words])
        k, keep, tag = index(x, True, slots)
        self.assertEqual(index(x, False, slots)[0].tolist(), k.tolist())
        self.assertTrue(keep.any() and not keep.all())
        for j, v in enumerate(words):
            bucket = h(v) >> 58
            self.assertEqual(bucket, k[j])
            freq, pick = max(
                (words.count(other), other)
                for other in words
                if h(other) >> 58 == bucket
            )
            self.assertEqual(tag[bucket], (h(pick) >> 50) & 255)
            self.assertEqual(keep[j], freq >= 2 and h(v) >> 50 == h(pick) >> 50)


if __name__ == "__main__":
    unittest.main()
