"""Reader checks use only saved aggregate measurements or tiny synthetic examples."""

import io
import unittest
from contextlib import redirect_stdout

import scorecard


class TestSummary(unittest.TestCase):
    def test_pair_before_median(self):
        def row(t):
            return {
                "ns": t,
                "uJ": t * 2,
                "cores": 1,
                "instructions": 100,
                "cycles": 12,
                "wape": 0,
            }

        data = {
            str(i): {"methods": {"regular": row(ref), "fast": row(value)}}
            for i, (value, ref) in enumerate(((1, 10), (3, 300), (8, 80)))
        }
        z = scorecard.compare(data, "regular", ("fast", "other"))
        self.assertEqual(list(z), ["fast"])
        self.assertEqual(z["fast"]["ns"], 3)
        self.assertEqual(z["fast"]["ns_ratio"], 0.1)
        self.assertEqual(z["fast"]["uJ_ratio"], 0.1)
        self.assertEqual(z["fast"]["meets_goal"], 3)

    def test_goal_needs_both_on_the_same_family(self):
        common = {"uJ": 10, "cycles": 10, "instructions": 10, "cores": 1}
        cases = [(10, 5), (11, 4), (2, 6)]
        runs = {
            str(i): {
                "methods": {
                    "regular": dict(common, ns=100, wape=0),
                    "candidate": dict(common, ns=ns, wape=error),
                }
            }
            for i, (ns, error) in enumerate(cases)
        }
        result = scorecard.compare(runs, "candidate", ["candidate"])
        self.assertEqual(result["candidate"]["meets_goal"], 1)

    def test_frontier_needs_a_strict_win_and_respects_energy(self):
        data = {
            "a": {"wape": 2, "ns": 30, "uJ": 8},
            "b": {"wape": 2, "ns": 30, "uJ": 9},
            "d": {"wape": 3, "ns": 35, "uJ": 6},
            "c": {"wape": 2, "ns": 30, "uJ": 8},
            "e": {"wape": 4, "ns": 3, "uJ": 9},
        }
        self.assertEqual(list(scorecard.frontier(data)), ["e", "a", "c", "d"])

    def test_missing_baseline_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "not timed"):
            scorecard.compare({"sample": {"methods": {}}}, "regular", ())

    def test_single_family_and_resolution(self):
        with redirect_stdout(io.StringIO()) as out:
            scorecard.show("complex", "o200k", "fast", False, True)
        self.assertIn("o200k", out.getvalue())
        self.assertIn("CPU cycles", out.getvalue())
        line = next(r for r in out.getvalue().splitlines() if r.startswith("Fast "))
        self.assertEqual(line.count("100.0%"), 2)
        self.assertEqual(scorecard.relative_cost(1e-7), "0.000010%")
        with self.assertRaisesRegex(ValueError, "Available families"):
            scorecard.show("complex", "unknown", "regular", False, False)

    def test_all_published_panels(self):
        for test in scorecard.TESTS:
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "regular", True, True)
                self.assertIn("Regular Tocolo", out.getvalue())
                self.assertIn("Balanced", out.getvalue())
                self.assertIn("Fast", out.getvalue())

    def test_clients_show_matching_native_controls(self):
        for caller, base, key in (
            ("node", "tokenx", "TokenX"),
            ("python", "tocount", "ToCount default"),
            ("python", "zlogic", "ZLogic"),
            ("go", "tokenestimate", "TokenEstimate"),
        ):
            for test in ("complex", "documents"):
                with self.subTest(test=test, caller=caller, reference=base):
                    with redirect_stdout(io.StringIO()) as out:
                        scorecard.show(test, None, base, True, True, caller)
                    view = out.getvalue()
                    self.assertIn("Rust Regular Tocolo", view)
                    self.assertIn("Rust Sampled Tocolo", view)
                    self.assertIn("kimi" if caller == "go" else "o200k", view)
                    line = next(
                        row for row in view.splitlines() if row.startswith(key + " ")
                    )
                    self.assertEqual(line.count("100.0%"), 2)
                    if caller == "go":
                        self.assertIn("Rust Balanced", view)
                    if caller == "node":
                        self.assertIn("UTF-16 units", view)

    def test_clients_reject_unmeasured_comparisons(self):
        for test, family, caller, ref in (
            ("mixed", None, "python", "regular"),
            ("complex", "kimi", "python", "regular"),
            ("documents", None, "rust", "tokenx"),
            ("complex", None, "node", "tocount"),
        ):
            with self.assertRaises(ValueError):
                scorecard.show(test, family, ref, False, False, caller)

    def test_clients_check_same_inputs(self):
        _, runs = scorecard.load("documents")
        runs["o200k"]["files"] = {}
        with self.assertRaisesRegex(ValueError, "measurements do not match"):
            scorecard.client("documents", "node", runs)


if __name__ == "__main__":
    unittest.main()
