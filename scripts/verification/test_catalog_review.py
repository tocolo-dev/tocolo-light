import unittest
from scripts.build_catalog import reviewed_metadata


class CatalogReview(unittest.TestCase):
    def test_preserve_routes_and_report_new_candidates(self):
        current = {"a": {"backend": "proxy", "limits": {"context_window": 8}}, "b": {}}
        proposed = {
            "a": {"backend": "o200k_base", "limits": {"context_window": 16}},
            "c": {"id": "c", "backend": "artifact"},
        }
        models, rates, review = reviewed_metadata(
            current,
            {"b": {"input": 200}},
            proposed,
            {"a": {"input": 9}, "c": {"input": 4}},
        )
        self.assertEqual(models["a"]["backend"], "proxy")
        self.assertEqual(models["a"]["limits"]["context_window"], 16)
        self.assertEqual(current["a"]["limits"]["context_window"], 8)
        self.assertEqual(set(models), {"a", "b"})
        self.assertEqual(set(rates), {"a", "b"})
        self.assertEqual(review["new_candidates"], [proposed["c"]])
        self.assertEqual(review["missing_identifiers"], ["b"])
        self.assertIn("backend", review["route_changes"]["a"])

    def test_missing_metadata_and_provider_changes_do_not_overwrite_rates(self):
        current = {"a": {"provider": "one"}, "b": {"limits": {"context_window": 8}}}
        previous = {"a": {"input": 5}, "b": {"input": 10}}
        models, rates, review = reviewed_metadata(
            current, previous, {"a": {"provider": "two"}, "b": {}}, {"a": {"input": 1}}
        )
        self.assertEqual(models, current)
        self.assertEqual(rates, previous)
        self.assertIsNone(review["pricing"]["b"]["candidate"])
        self.assertIsNone(review["limits"]["b"]["candidate"])
