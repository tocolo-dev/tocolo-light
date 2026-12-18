"""Checks for the two alignment sums, replacement sites and setup costs."""

import unittest

import numpy as np
from grid_inputs import block
from steady_benchmark import NEW, panels
from steady_report import Both, crossover


class TestSteady(unittest.TestCase):
    def test_alignment_includes_the_missing_start(self):
        data = [bytes([65]) * n for n in range(1, 15)]
        b = Both(data)
        mass = np.full(sum(map(len, data)), 32)
        a, c = b.lanes(mass)
        np.testing.assert_array_equal(a, [(n + 1) // 2 * 32 for n in range(1, 15)])
        np.testing.assert_array_equal(c, [n // 2 * 32 + 64 for n in range(1, 15)])
        np.testing.assert_array_equal(a + c, b.n * 32 + 64)

    def test_word_context_and_hash(self):
        strings = ["1", "🍿", "안녕", "12345", "Which table?", "и" * 32]
        data = [s.encode() for s in strings]
        b = Both(data)
        keys = []
        for raw in data:
            pad = b"\xff\xff" + raw + b"\xff" * 3
            for i in range(len(raw)):
                w = int.from_bytes(pad[i : i + 6], "little")
                h = (w * 0x9E3779B97F4A7C15) % 2**64
                k = (w >> 8) & 0xFFFFFFFF
                keys.append(
                    (
                        k & 0xFFFFFF,
                        (k * 0x9E3779B9) % 2**32 >> 12,
                        h >> 43,
                        (h >> 35) & 255,
                    )
                )
        actual = np.stack((b.three, b.four, b.slot, b.tag), axis=1)
        np.testing.assert_array_equal(actual, keys)

    def test_round_once_and_clamp(self):
        tables = (
            np.full(1 << 24, 96, dtype="u1"),
            np.zeros(1 << 20, dtype="i1"),
            np.zeros(1 << 21, dtype="u1"),
            np.zeros(1 << 21, dtype="i1"),
        )
        b = Both([b"X" * n for n in range(1, 20)])
        direct = np.full(1 << 24, 96, dtype="u1")
        out = b.predict(tables, direct)
        for name in NEW:
            np.testing.assert_array_equal(out[name], b.n // 4 + 1)
        tables[0].fill(0)
        changed = b.predict(tables, direct)
        self.assertTrue((changed["steady6"] == 1).all())
        self.assertTrue((changed["raw3"] == 1).all())
        np.testing.assert_array_equal(changed["steady3"], out["steady3"])
        tables[0].fill(255)
        self.assertTrue((b.predict(tables, direct)["steady6"] == b.n).all())

    def test_site_selection_checks_all_three_positions_and_byte_offsets(self):
        s = "こんにちは 🚃 가" * 1900
        texts = [t for k in (128, 250, 767, 1024, 4097, 13333) for t in block(s, 2, k)]
        result = list(panels(texts))
        self.assertEqual(result, list(panels(texts)))
        self.assertEqual(len(result), 3)
        for _, ids, items in result:
            self.assertEqual({k % 6 for k in ids}, {2, 4, 5})
            for k, (base, at, c) in zip(ids, items, strict=True):
                raw = base.encode()
                self.assertEqual(raw[:at] + c.encode() + raw[at:], texts[k].encode())

    def test_crossover_needs_a_strict_win(self):
        values = {
            "build3": 1.0,
            "preview3": 0.1,
            "steady3": 1.0,
            "build4": 3.4,
            "build6": 3.0,
            "preview4": 0.2,
            "preview6": 0.25,
            "steady4": 1.0,
            "steady6": 1.0,
            "selective": 0.25,
            "next_balanced": 0.1,
            "regular": 4,
        }
        z = crossover({k: {"ns": v, "uJ": v} for k, v in values.items()})
        self.assertEqual(z["3_vs_steady3"]["ns"], 2)
        self.assertEqual(z["4_vs_steady4"]["ns"], 5)
        self.assertEqual(z["6_vs_steady6"]["uJ"], 4)
        self.assertIsNone(z["6_vs_selective"]["ns"])
        self.assertIsNone(z["4_vs_next_balanced"]["uJ"])
        self.assertEqual(z["4_vs_regular"]["ns"], 1)


if __name__ == "__main__":
    unittest.main()
