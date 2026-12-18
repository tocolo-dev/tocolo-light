"""Independent checks of fixed locations, append events and phrase boundaries."""

import unittest

import grid_audit as audit
import grid_benchmark as suite
import grid_inputs as inputs
import grid_report as report
import numpy as np


class TestGrid(unittest.TestCase):
    def test_nested_and_balanced_blocks(self):
        blocks = np.arange(2048)
        survivors = set(blocks)
        for depth in range(9):
            d = np.full_like(blocks, depth)

            def at(t, d=d):
                return audit.weights(blocks, d, np.full_like(d, t))

            full = at(0)
            almost = at(audit.SCALE)
            self.assertEqual(set(np.flatnonzero(full)), survivors)
            for density in (0, 1, 41801, audit.SCALE):
                w = at(density)
                totals = w.reshape(-1, 2 << depth).sum(1)
                self.assertEqual(set(totals), {2 * audit.SCALE})
            survivors = set(np.flatnonzero(almost))
            self.assertEqual(len(survivors), 1024 >> depth)

    def test_holds_and_ramps(self):
        for small, first in [(True, 1024), (False, 2048)]:
            self.assertEqual(audit.phases(first - 1, small), (0, 0))
            self.assertEqual(audit.phases(first, small), (0, 0))
            self.assertEqual(audit.phases(first * 3 // 2, small), (0, audit.SCALE // 2))
            self.assertEqual(audit.phases(first * 2, small), (1, 0))
        self.assertEqual(audit.phases(15376, False), (2, 0))
        self.assertEqual(audit.phases(24576, False), (2, audit.SCALE // 2))
        self.assertEqual(audit.phases(65535, False), (3, 0))
        self.assertEqual(audit.phases(131072, False), (4, 0))

    def test_vector_geometry_for_even_and_odd_inputs(self):
        cases = [
            b"abcdef" * (n // 6) + b"abcdef"[: n % 6]
            for n in (136, 137, 2053, 4096, 4097, 4104, 8197, 32768, 65536)
        ]
        plan = audit.Positions(cases)
        self.assertEqual(plan.length.tolist(), list(map(len, cases)))
        lengths = np.array(list(map(len, cases)))
        np.testing.assert_array_equal(
            plan.sum(plan.ends), (lengths + 1) // 2 - plan.pairs
        )
        bits = []
        for text in cases:
            raw = b"\xff\xff" + text + b"\xff" * 6
            for j in range(0, len(text), 2):
                bits.append(int.from_bytes(raw[j + 1 : j + 4], "little"))
        np.testing.assert_array_equal(plan.triple, bits)
        for small in (True, False):
            limit = 1024 if small else 2048
            w, mass, read = plan.plans[small]
            self.assertTrue((w[plan.ends] == 0).all())
            self.assertTrue((mass > 0).all())
            use = plan.pairs <= limit
            np.testing.assert_array_equal(2 * plan.pairs[use], read[use])

    def test_equal_sizes_and_valid_character_edges(self):
        s = "😀 abc日本語👍🏻한국어" * 80
        for j in range(50):
            for pos in range(128, 134):
                a, b, c, d, e, f = inputs.block(s, j, pos)
                self.assertEqual(b[:-1], a)
                self.assertEqual(c[:-1], b)
                self.assertEqual(d[:-1], c)
                self.assertEqual(e[1:], b)
                mid = len(b) // 2
                self.assertEqual(f[:mid] + f[mid + 1 :], b)
                self.assertEqual(e[0], c[-1])
                self.assertEqual(f[mid], c[-1])
                self.assertLessEqual(len(b.encode()), pos)
                self.assertGreater(len(c.encode()), pos)

    def test_phrase_coverage_includes_runs(self):
        self.assertTrue(suite.uses_price("東京----大阪"))
        self.assertTrue(suite.uses_price("首尔"))
        self.assertFalse(suite.uses_price("首"))
        self.assertFalse(suite.uses_price("😀" * 42))
        self.assertFalse(suite.uses_price("한국어" * 456))

    def test_changes_keep_documents_and_tokenizers_together(self):
        delta = np.array([[1, 0, 1], [0, 0, 0]])
        methods = {name: delta.copy() for name in suite.OPS}
        methods["next_fast"] -= 2
        answer = report.paired_changes(delta, methods, ["a", "a", "b"])
        self.assertEqual(answer["clusters"], 2)
        row = answer["mean_abs_difference_tokens"]["grid_fast_minus_next_fast"]
        self.assertEqual(row["point"], -2)
        self.assertEqual(row["ci95"], [-2, -2])
        self.assertEqual(
            report.describe(methods["next_fast"], delta)["false_decreases"], 6
        )


if __name__ == "__main__":
    unittest.main()
