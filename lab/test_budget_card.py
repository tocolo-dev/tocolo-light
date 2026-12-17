"""Read the checked budget tables with the standard library."""

import io
import json
import unittest
from contextlib import redirect_stdout

import budget_card


class TestBudgetCard(unittest.TestCase):
    def test_display_only_measured_costs(self):
        for g in budget_card.GROUPS:
            for width in (0, 5, 10, 20):
                with (
                    self.subTest(group=g, width=width),
                    redirect_stdout(io.StringIO()) as result,
                ):
                    budget_card.show(g, band=width)
                    text = result.getvalue()
                    self.assertIn("Bad accepts", text)
                    self.assertIn("Selective", text)
                    self.assertEqual("ns/call" in text, width in (0, 10))
        with redirect_stdout(io.StringIO()) as result:
            budget_card.show("documents", 2048, 10)
            self.assertNotIn("ns/call", result.getvalue())
        with self.assertRaisesRegex(ValueError, "Available budgets"):
            budget_card.show("complex", 42, 10)
        self.assertEqual(budget_card.rate(1, 0), "—")

    def test_no_extra_errors_from_rechecking(self):
        report = json.loads((budget_card.DOCS / "budgets.json").read_bytes())
        for group, runs in report["timings"].items():
            for limit, results in report["decisions"][group].items():
                self.assertEqual(
                    results["cases"],
                    len(report["family_order"])
                    * next(iter(runs.values()))["documents"],
                )
                for key, rows in results["methods"].items():
                    with self.subTest(group=group, limit=limit, method=key):
                        n = results["cases"]
                        checked = 0
                        wrong = n
                        for width in report["exact_band_pct"]:
                            d = rows[str(width)]
                            self.assertGreaterEqual(d["retried"], checked)
                            self.assertLessEqual(d["wrong"], wrong)
                            self.assertEqual(d["wrong"], sum(d["wrong_by_family"]))
                            self.assertEqual(
                                d["wrong"], d["accepted_too_large"] + d["rejected_fits"]
                            )
                            self.assertLessEqual(d["wrong"] + d["retried"], n)
                            self.assertLessEqual(
                                d["wrong_near"] + d["retried_near"], results["near"]
                            )
                            wrong = d["wrong"]
                            checked = d["retried"]


if __name__ == "__main__":
    unittest.main()
