"""Offline response checks shared by archived and live embedding probes."""

import unittest
from decimal import Decimal

from scripts.verification import live_router as router


class EmbeddingReceipts(unittest.TestCase):
    def observe(self, vector, **extra):
        response = {
            "model": "example",
            "usage": {"prompt_tokens": 7, "total_tokens": 7, "cost": "0.01", **extra},
            "data": [{"index": 0, "embedding": vector}],
        }
        return router.observation(response, "example", "example", router.EMBED)

    def test_float_and_decimal_vectors(self):
        vector = [0, 0.5, Decimal("-0.125")]
        for extra in ({}, {"completion_tokens": 0}):
            self.assertEqual(
                self.observe(vector, **extra),
                {"live_tokens": 7, "served": "example", "cost_usd": "0.01"},
            )

    def test_unusable_embedding_keeps_charge_but_no_count(self):
        for value in (None, True, "1", {}, float("nan"), Decimal("Infinity")):
            with self.subTest(value=value):
                with self.assertRaises(router.FailedRequest) as err:
                    self.observe([0.5, value])
                self.assertEqual(err.exception.cost_usd, "0.01")
        for output in (True, -1, 1, None):
            with self.subTest(output=output):
                with self.assertRaises(router.FailedRequest) as err:
                    self.observe([0.5], completion_tokens=output)
                self.assertEqual(err.exception.cost_usd, "0.01")
