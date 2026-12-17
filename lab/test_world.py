"""Check the length bound with no external inputs."""

import unittest

import numpy as np
from length_bound import bounds
from profiles import PROFILES


class Length(unittest.TestCase):
    def test_identical_lengths(self):
        lengths = np.array([4, 2, 4, 9, 2, 2, 2, 4])
        tokens = np.array([7, 1, 5, 3, 9, 2, 3, 1])
        y = np.tile(tokens[:, None], (1, len(PROFILES)))
        results = bounds(lengths, y)
        optimum = sum(
            min(abs(tokens[lengths == k] - x).sum() for x in range(1, 10))
            for k in set(lengths)
        )
        self.assertEqual(
            results["minimum_wape"], round(optimum * 100 / tokens.sum(), 4)
        )
        self.assertEqual(results["rows_in_collisions"], 7)
        self.assertEqual(bounds(np.arange(len(tokens)), y)["minimum_wape"], 0)


if __name__ == "__main__":
    unittest.main()
