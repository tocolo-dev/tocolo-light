"""Validate slot ownership and the stored quantized outputs."""

import unittest
from collections import Counter
from unittest.mock import patch

import fold_fit
import numpy as np


class CompactTest(unittest.TestCase):
    def test_slots(self):
        rows = [b"abcdef", b"abcdXY", b"!bcdee", b"abcdeX", b"abcdeX", b"!bcdee"]
        rows += [b"xyyZZX", b"zz1111", b"z\0xyz!"]
        outer = np.array([int.from_bytes(x, "little") for x in rows], np.uint64)
        words = (outer >> 8).astype(np.uint32)
        for method in ("suffix", "fold"):

            def key(row, method=method):
                center = int.from_bytes(row[1:5], "little")
                if method == "suffix":
                    return center & 0xFFFFFF, row[4]
                addr = (center * 2654435769 & 0xFFFFFFFF) >> 12
                return addr, row[0] | (row[5] << 8)

            active, tags, idx = fold_fit.split(words, outer, method)
            for row, j in zip(rows, idx, strict=True):
                addr, edge = key(row)
                hits = Counter(k for a, k in map(key, rows) if a == addr)
                best = max(hits, key=lambda k: (hits[k], k))
                self.assertEqual(addr, active[j // 2])
                self.assertEqual(best, tags[j // 2])
                self.assertEqual(j % 2, int(edge == best))
            p = np.array([0, 2, 2, len(rows)], "i4")
            x = fold_fit.features(idx, p, len(active), np.array([1, 3, 2], "f4"))
            self.assertEqual(x.sum(axis=1).A1.tolist(), [2, 0, 2 * (len(rows) - 2)])

    @patch("fold_fit.TRI", 3)
    @patch("fold_fit.FOUR", 3)
    def test_outputs(self):
        ids = np.array([0, 2], "u4")
        extra = np.array([1, -3, 0, -0.5], "f4")
        raw = bytes([32, 64, 199])
        tags = np.array([0, 255], "<u2")
        single = fold_fit.pack("suffix", raw, ids, tags, extra)
        self.assertEqual(single, bytes([0, 0, 96, 0, 0, 0, 64, 64, 255, 0, 199, 167]))
        edges = np.array([257, 0x1234], "<u2")
        double = fold_fit.pack("fold", raw + bytes([48, 250, 245]), ids, edges, extra)
        self.assertEqual(
            double, bytes([1, 1, 127, 160, 0, 0, 244, 244, 52, 18, 234, 202])
        )


if __name__ == "__main__":
    unittest.main()
