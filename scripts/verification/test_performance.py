import unittest
from compare_performance import summarize


class PairedTimings(unittest.TestCase):
    def test_repeated_slowdown_only(self):
        flat = ([100] * 12, [100] * 12)
        slow = ([100] * 12, [110] * 12)
        self.assertFalse(summarize([flat, slow, flat])["investigate"])
        self.assertFalse(summarize([slow, flat, slow])["investigate"])
        result = summarize([slow, flat, slow, slow])
        self.assertTrue(result["investigate"])
        self.assertEqual(result["median_change_pct"], 10)
        self.assertEqual(result["median_ns"], [100, 110])
