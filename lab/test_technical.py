"""Check byte layouts independently of the table fits."""

import random
import unittest

import numpy as np
from block_fit import combine
from language_fit import phases
from stencil_fit import MASKS, project
from technical_inputs import schema


class Technical(unittest.TestCase):
    def test_synthetic_layout(self):
        left, right = random.Random(97), random.Random(97)
        sample = [schema(left) for _ in range(256)]
        self.assertEqual(sample, [schema(right) for _ in range(256)])
        self.assertTrue(
            all(s.lower().startswith(("create table ", "insert into ")) for s in sample)
        )
        self.assertTrue(any("\n" in x and x.count(";") > 1 for x in sample))

    def test_all_partial_blocks(self):
        texts = [bytes(range(1, n + 1)) for n in range(1, 101)]
        texts += [b"\0", b"x", "🍎🚶\0🪷".encode(), "え".encode()]
        words, _, ptr = phases(texts)
        wide, rows, first = combine(words, ptr)
        offsets = [0]
        scalar, indices = [], []
        for j, s in enumerate(texts + [t[1:] for t in texts]):
            last = j >= len(texts)
            prefix = texts[j - len(texts)][:1] if last else b"\xff"
            padded = prefix + s + b"\xff" * 5
            for k in range(0, len(s), 4):
                scalar.append(int.from_bytes(padded[k : k + 6], "little"))
                indices.append(int(ptr[j]) + k // 2)
            offsets.append(len(scalar))
        np.testing.assert_array_equal(wide, scalar)
        np.testing.assert_array_equal(rows, offsets)
        np.testing.assert_array_equal(first, indices)

    def test_addresses(self):
        words = np.array(
            [int.from_bytes(b"aBcDEF\0\0", "little"), 0xFFFF22ABBA77], dtype=np.uint64
        )
        self.assertEqual(len(set(MASKS.values())), len(MASKS))
        for label, mask in MASKS.items():
            expected = [
                (((int(v) & mask) * 11400714819323198485) % (1 << 64)) >> 43
                for v in words
            ]
            np.testing.assert_array_equal(project(words, label), expected)
        self.assertEqual(
            MASKS["rim"].to_bytes(6, "little"), b"\xe0\xff\xff\xff\xff\xe0"
        )
        self.assertEqual(
            MASKS["outer"].to_bytes(6, "little"), b"\xe0\xdf\xff\xff\xdf\xe0"
        )


if __name__ == "__main__":
    unittest.main()
