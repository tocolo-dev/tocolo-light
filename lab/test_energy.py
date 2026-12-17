"""Unit checks for energy, parallel occupancy and accuracy denominators."""

import unittest

from energy import ROUNDS
from energy_report import errors, timing


class EnergyTest(unittest.TestCase):
    def test_units(self):
        # 3 passes of 4 calls, 2 ms elapsed, 6 ms summed worker time.
        # 24,000 nJ / 12 calls = 2 µJ per call = 2 J per million calls.
        def process(factor):
            rows = [
                {
                    "op": "test",
                    "trial": i,
                    "reps": 3,
                    "energy_nj": 24000 * factor,
                    "wall_ns": 2_000_000,
                    "cpu_ns": 6_000_000,
                    "instructions": 360,
                    "cycles": 120,
                }
                for i in range(ROUNDS)
            ]
            rows[0]["energy_nj"] *= 100
            return {"measurements": rows}

        row = timing([process(n) for n in (1, 4, 2)], "test", 4, 40)
        self.assertEqual(row["uJ"], 4)
        self.assertEqual(row["cores"], 3)
        self.assertEqual(row["cpu_ns"], 500000)
        self.assertEqual(row["J_per_million_input_tokens"], 0.4)
        self.assertEqual(row["instructions"], 30)
        self.assertEqual(row["cycles"], 10)
        self.assertEqual(row["process_uJ"], [2, 8, 4])

    def test_equal_over_and_undercounts_do_not_cancel(self):
        row = errors([10, 20, 70], [10, 22, 68])
        self.assertEqual(row["bias_pct"], 0)
        self.assertEqual(row["wape"], 4)
        self.assertEqual(row["within_5_pct_20_plus"], 50)
        self.assertEqual(row["p90_pct_20_plus"], 10)

    def test_five_percent_inclusive(self):
        self.assertEqual(errors([20], [19])["within_5_pct_20_plus"], 100)


if __name__ == "__main__":
    unittest.main()
