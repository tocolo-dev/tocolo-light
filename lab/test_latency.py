"""Use small arrays to check single-call latency accounting."""

import unittest

import latency
import numpy as np


class TestLatency(unittest.TestCase):
    def test_bins_are_disjoint_and_include_the_upper_limit(self):
        sizes = np.array([0, 128, 129, 2048, 2049, 8192, 8193])
        bins = latency.length_bins(sizes)
        np.testing.assert_array_equal(sum(bins.values()), np.ones_like(sizes))
        self.assertEqual(
            [list(sizes[mask]) for mask in bins.values()],
            [[0, 128], [129, 2048], [2049, 8192], [8193]],
        )

    def test_higher_quantile_pools_passes_and_processes_before_families(self):
        samples = np.arange(200).reshape(2, 5, 20)
        runs = {"method": list(samples), "floor": list(np.zeros_like(samples))}
        all_values = latency.summarize(runs, np.ones(20, dtype=bool))
        self.assertEqual(all_values["method"], {"p50": 100, "p95": 190, "p99": 198})
        self.assertEqual(all_values["floor"], {"p50": 0, "p95": 0, "p99": 0})
        selected = latency.summarize(runs, np.arange(20) == 1)
        self.assertEqual(selected["method"], {"p50": 101, "p95": 181, "p99": 181})
        profiles = {"a": {"all": all_values}, "b": {"all": selected}}
        result = latency.typical(profiles)
        self.assertEqual(
            result["all"]["method"], {"p50": 100.5, "p95": 185.5, "p99": 189.5}
        )


if __name__ == "__main__":
    unittest.main()
