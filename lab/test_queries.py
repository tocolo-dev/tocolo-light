"""Unit checks for query calibration and source-aware evaluation."""

import random
import unittest

import numpy as np
from query_inputs import query
from query_report import statement, stats


class Queries(unittest.TestCase):
    def test_generator(self):
        a, b = random.Random(16), random.Random(16)
        texts = [query(a) for _ in range(512)]
        self.assertEqual(texts, [query(b) for _ in range(512)])
        self.assertTrue(all(statement(t.encode()) for t in texts))
        self.assertTrue(all(t.lower().startswith("select ") for t in texts))
        self.assertTrue(all(";" not in t[:-1] for t in texts))
        self.assertTrue(any("\n" in t for t in texts))
        self.assertTrue(any(" join " in t.lower() for t in texts))
        self.assertTrue(any("group by" in t.lower() for t in texts))

    def test_routing(self):
        for text in (b"  with x", b"SeLeCt\ta", b"\r\nINSERT\n", b"create view"):
            self.assertTrue(statement(text))
        for text in (b"selection", b"with", b"without", b"select!", b""):
            self.assertFalse(statement(text))

    def test_family_weighting_and_thresholds(self):
        y = np.array([[10, 20], [5, 40]])
        pred = np.array([[9, 21], [7, 38]])
        metrics = stats(y, pred)
        self.assertEqual(metrics["wape"], round(100 * (2 / 30 + 4 / 45) / 2, 5))
        self.assertEqual(metrics["bias"], 0)
        self.assertEqual(metrics["within_1_under_20"], 50)
        self.assertEqual(metrics["within_5_pct_20_plus"], 100)
        self.assertEqual(metrics["families_under_5"], 0)


if __name__ == "__main__":
    unittest.main()
