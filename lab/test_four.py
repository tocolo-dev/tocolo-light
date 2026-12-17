"""Check the four-byte design with no external inputs."""

import unittest

import numpy as np
from four_fit import LAYOUTS, anchor, blocks, labels, matrix, quantize


class Blocks(unittest.TestCase):
    def test_padding(self):
        texts = [b"w", b"aa", b"abc", "八?".encode(), b"abcde", b"123456", b"word here"]
        words, n, ptr = blocks(texts)
        source = [(j % 3) != 1 for s in texts for j in range(len(s))]
        starts = np.asarray(source + [False], dtype=np.float32)
        y = labels(starts, n, ptr)
        for k, t in enumerate(texts):
            v = slice(ptr[k], ptr[k + 1])
            self.assertEqual(words[v].tobytes(), t.ljust(4 * len(words[v]), b"\xff"))
            for j, i in enumerate(range(0, len(t), 4)):
                truth = [int(p < len(t) and p % 3 != 1) for p in range(i, i + 4)]
                a, b, c, d = truth
                self.assertEqual(
                    [row[ptr[k] + j] for row in y], [a + b - 0.625 * (j == 0), c, d]
                )

    def test_index(self):
        word = np.asarray([0xABCDEF12, 0x12345678, 0x9B8F81E2, 0xFFFFFFFF], np.uint32)
        for layout in LAYOUTS.values():
            expected = []
            for w in word.tolist():
                a, b, c, d = w.to_bytes(4, "little")
                bits = layout.bits
                last = d % (1 << bits) if layout.low else d >> (8 - bits)
                expected.append(
                    (a >> (8 - bits))
                    + (b << bits)
                    + (c << (bits + 8))
                    + (last << (bits + 16))
                )
            self.assertEqual(layout.index(word).tolist(), expected)

    def test_quantization(self):
        words, n, ptr = blocks([b"cat", b"abcd" * 2, b"345678"])
        mask = np.asarray([int(i % 2 == 0) for i in range(sum(n) + 1)], np.float32)
        y = labels(mask, n, ptr)
        layout = LAYOUTS["patch"]
        design, keys, widths, active = matrix(layout, words, ptr)
        initial = anchor(keys, widths, y)
        blob = quantize(layout, initial, active, widths)
        self.assertEqual(len(blob), layout.size + layout.slots)
        score = (np.frombuffer(blob, "u1")[layout.index(words)].astype(float) - 32) / 64
        score += np.frombuffer(blob, "i1", offset=layout.size)[keys[-1]] / 32
        self.assertTrue(
            np.all(
                abs(np.add.reduceat(score, ptr[:-1]) - design @ initial)
                <= np.diff(ptr) * 3 / 128 + 1e-6
            )
        )


if __name__ == "__main__":
    unittest.main()
