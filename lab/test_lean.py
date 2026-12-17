"""Check source injection, joint priors and the multi-family ordering."""

import unittest
from unittest.mock import patch

import columns_benchmark as columns
import lean_benchmark
import lean_fit
import numpy as np
from block_fit import combine
from boundary_fit import MODELS, features
from language_fit import phases
from profiles import ROOT


class Layout(unittest.TestCase):
    def test_column_order(self):
        self.assertEqual(columns.names(4), ["o200k", "gemma4", "llama4", "qwen4"])
        self.assertEqual(len(set(columns.ORDER)), len(columns.EXACT))
        self.assertEqual(set(columns.EXACT), set(columns.ORDER))
        self.assertEqual(max(columns.WIDTHS), len(columns.EXACT))

    def test_transform_once(self):
        source = (ROOT / "lab/block.rs").read_text()
        patched = lean_benchmark.choices(source)
        self.assertIn("select::signed::<PICK>", patched)
        self.assertIn("first_chunk::<2>()", patched)
        with self.assertRaises(ValueError):
            lean_benchmark.choices(patched)

    def test_exclude_invalid_rows_before_prior(self):
        texts = [b"ab", b"X", b"abcde", b"Hi"]
        # No blank calibration examples. Single bytes give an empty second alignment.
        words, _, ptr = phases(texts)
        _, rows, first = combine(words, ptr)
        keep = np.tile([True, False, True, False], 2)
        pairs = keep.repeat(np.diff(ptr))
        blocks = keep.repeat(np.diff(rows))
        for name in ("direct", "corrected"):
            _, keys, _, triples = features(words, ptr, MODELS[name])
            width = (1 << MODELS[name].bits) if MODELS[name].bits else 0
            ids = np.arange(len(first), dtype=np.int32)
            active = np.ones(len(first), bool)

            results = []
            for bad in (0, 0.99):
                labels = tuple(
                    np.where(pairs, 0.2, bad).astype(np.float32) for _ in range(2)
                )
                with patch.object(lean_fit, "SLOTS", len(ids)):
                    results.append(
                        lean_fit.initial(
                            keys,
                            labels,
                            width,
                            len(triples),
                            first,
                            ids,
                            active,
                            pairs,
                            blocks,
                        )
                    )

            a, b = results
            np.testing.assert_array_equal(a, b)
            self.assertTrue((a[-len(ids) :][~blocks] == 0).all())
            self.assertTrue(np.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
