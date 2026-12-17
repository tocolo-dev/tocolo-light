"""Exercise compact quantization and both scoring alignments without the corpora."""

import unittest

import numpy as np
from boundary_fit import GROUPS, PAIR_COUNT, windows
from compact_fit import pack
from context_fit import pack_pairs
from language_fit import aligned_labels, phases
from stride_fit import design, prior, starts


class PanelTraining(unittest.TestCase):
    def test_quantization(self):
        values = np.array([-2, -1, -0.5, 0, 0.5, 1, 2, 3], np.float32)
        self.assertEqual(list(pack(values)), [0, 0, 32, 64, 96, 128, 192, 255])
        weights = np.zeros(GROUPS + 256 + PAIR_COUNT, np.float32)
        weights[GROUPS + ord("a")] = 0.125
        ab = int.from_bytes(b"ab", "little")
        weights[GROUPS + 256 + ab] = 0.5
        table = pack_pairs(weights)
        self.assertEqual(
            (len(table), table[ab], table[PAIR_COUNT + ab]), (131072, 104, 96)
        )

    def test_offset_one(self):
        texts = [b"x", b"hi", "ñ".encode(), b"abc", b"y", "☕!".encode(), b"world"]
        words, n, ptr = phases(texts)
        mask = np.asarray(
            [int(i % 3 == 0) for t in texts for i in range(len(t))] + [0], np.float32
        )
        right, left = aligned_labels(mask, n, ptr)
        self.assertEqual(len(words), sum(map(len, texts)))
        for j, t in enumerate(texts):
            pad = b"\xff" + t + b"\xff\xff"
            for phase in (0, 1):
                row = j + phase * len(texts)
                rng = range(phase, len(t), 2)
                k = slice(ptr[row], ptr[row + 1])
                self.assertEqual(
                    words[k].astype("<u4").tobytes(),
                    b"".join(pad[i : i + 4] for i in rng),
                )
                self.assertEqual(left[k].tolist(), [int(i % 3 == 0) for i in rng])
                self.assertEqual(
                    right[k].tolist(),
                    [int(i + 1 < len(t) and (i + 1) % 3 == 0) for i in rng],
                )

    def test_stride_residual(self):
        w, l, p = windows([b"xyz", b"a", b"ab", b"cdxyz"], 3)
        x, keys, triples = design(w >> 8, p)
        labels = starts(np.array([1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0], np.float32), l, p)
        k = np.arange(len(w))
        for packed in (False, True):
            a = prior(
                keys, labels, len(triples), context=k, width=len(k), packed=packed
            )
            design_size = GROUPS + 256 + PAIR_COUNT if packed else x.shape[1]
            self.assertEqual(len(a), design_size + len(k))
            self.assertTrue(np.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
