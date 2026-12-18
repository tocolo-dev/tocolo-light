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
        for test, (report, _, _) in scorecard.TESTS.items():
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "regular", True, True)
                labels = {
                    line.partition("  ")[0] for line in out.getvalue().splitlines()
                }
                self.assertIn("Regular Tocolo", labels)
                if report == "hangul":
                    self.assertIn("Separate repeated runs", labels)
                    self.assertIn("Selective", labels)
                else:
                    self.assertIn("Balanced", labels)
                    self.assertIn("Fast", labels)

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
                        row
                        for row in view.splitlines()
                        if row.partition("  ")[0] == key
                    )
                    self.assertEqual(line.count("100.0%"), 2)
                    if caller == "go":
                        self.assertIn("Rust Balanced", view)
                    if caller == "node":
                        self.assertIn("UTF-16 units", view)

    def test_layouts_agree_and_three_bits_can_be_a_baseline(self):
        for test in ("suffix-pilot", "suffix", "suffix-long"):
            with self.subTest(test=test):
                _, runs = scorecard.load(test)
                for row in runs.values():
                    methods = row["methods"]
                    for width in ("2", "3", "4"):
                        for variant in ("adjacent", "packed"):
                            self.assertEqual(
                                methods[variant + width]["wape"],
                                methods["suffix" + width]["wape"],
                            )
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "three", False, False)
                view = out.getvalue()
                base = next(
                    line
                    for line in view.splitlines()
                    if line.startswith("Three extra bits ")
                )
                self.assertEqual(base.count("100.0%"), 2)
                self.assertIn("Four extra bits", view)
                self.assertIn("Four bits, adjacent", view)
                self.assertNotIn("bits, packed", view)

    def test_selective_reference(self):
        for test in ("everyday", "longform", "guard", "phrases"):
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "selective", False, False)
                row = next(
                    s
                    for s in out.getvalue().splitlines()
                    if s.startswith("Selective ") and not s.startswith("Selective with")
                )
                self.assertEqual(row.count("100.0%"), 2)

    def test_clients_reject_unmeasured_comparisons(self):
        for test, family, caller, ref in (
            ("mixed", None, "python", "regular"),
            ("complex", "kimi", "python", "regular"),
            ("documents", None, "rust", "tokenx"),
            ("complex", None, "node", "tocount"),
        ):
            with self.assertRaises(ValueError):
                scorecard.show(test, family, ref, False, False, caller)

    def test_default_order_and_reference_row(self):
        with redirect_stdout(io.StringIO()) as out:
            scorecard.show("everyday", None, "regular", False, False)
        rows = [s for s in out.getvalue().splitlines() if s.endswith(("/19", "—"))]
        self.assertGreater(len(rows), 5)
        ns = [float(s.split()[-5].replace(",", "")) for s in rows]
        self.assertEqual(ns, sorted(ns))
        self.assertTrue(
            next(s for s in rows if s.startswith("Regular Tocolo")).endswith("—")
        )

    def test_indexed_and_single_have_the_same_error(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "phrases":
                continue
            with self.subTest(test=test):
                _, runs = scorecard.load(test)
                for row in runs.values():
                    m = row["methods"]
                    self.assertEqual(m["ending"]["wape"], m["folded"]["wape"])
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "indexed", False, False)
                value = next(
                    s
                    for s in out.getvalue().splitlines()
                    if s.startswith("Indexed phrase score")
                )
                self.assertEqual(value.count("100.0%"), 2)

    def test_clients_check_same_inputs(self):
        _, runs = scorecard.load("documents")
        runs["o200k"]["files"] = {}
        with self.assertRaisesRegex(ValueError, "measurements do not match"):
            scorecard.client("documents", "node", runs)

    def test_density_controls(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "density":
                continue
            with self.subTest(test=test):
                _, runs = scorecard.load(test)
                for row in runs.values():
                    methods = row["methods"]
                    self.assertEqual(
                        methods["vector512"]["wape"], methods["scalar512"]["wape"]
                    )
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "simd", False, True)
                view = out.getvalue()
                self.assertIn("CPU cycles", view)
                self.assertIn("Fast sample 512 B", view)
                self.assertIn("SIMD 512 B and 2 KiB", view)
                self.assertIn("Paired 512 B and 2 KiB", view)
                self.assertIn("One table 512 B and 4 KiB", view)

    def test_alphabet_controls(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "kana":
                continue
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "expanded", True, False)
                view = out.getvalue()
                self.assertIn("Require full coverage", view)
                self.assertIn("Expanded dictionary", view)
                self.assertIn("Regular Tocolo", view)

    def test_index_controls(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "lexicon":
                continue
            with self.subTest(test=test):
                _, rows = scorecard.load(test)
                for row in rows.values():
                    methods = row["methods"]
                    self.assertEqual(
                        methods["index10"]["wape"], methods["linear10"]["wape"]
                    )
                    self.assertEqual(
                        methods["index10"]["wape"], methods["triples10"]["wape"]
                    )
                    self.assertEqual(
                        methods["walk"]["wape"], methods["mixed10"]["wape"]
                    )
                    self.assertEqual(
                        methods["walk_local"]["wape"], methods["local10"]["wape"]
                    )
                    self.assertEqual(
                        methods["separated"]["wape"], methods["shortcut"]["wape"]
                    )
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "lexicon", False, False)
                self.assertIn("Index to ten", out.getvalue())
                self.assertIn("Calibration to four", out.getvalue())
                self.assertIn("Separate repeated runs", out.getvalue())

    def test_grid_comparison_includes_switches_and_controls(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "grid":
                continue
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "grid", False, True)
                view = out.getvalue()
                self.assertIn("Keep first 4 KiB", view)
                self.assertIn("Fade before 512 B", view)
                self.assertIn("Fixed positions, four bytes", view)
                self.assertIn("Quarter detailed windows", view)

    def test_edit_costs_make_setup_visible(self):
        for test, (doc, _, _) in scorecard.TESTS.items():
            if doc != "steady":
                continue
            live = test.startswith("live-")
            with self.subTest(test=test):
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(
                        test, None, "edit" if live else "steady", False, True
                    )
                view = out.getvalue()
                self.assertIn("Both alignments, six bytes", view)
                self.assertEqual("Cached rows exclude the initial scan" in view, live)
                self.assertEqual("Cached edit site, six bytes" in view, live)
                self.assertEqual("Prepare and edit, four bytes" in view, live)

    def test_compare_proposals_on_equal_terms(self):
        for test, first_win in (
            ("live-small", 5),
            ("live-medium", 4),
            ("live-long", 16),
        ):
            with self.subTest(test=test):
                _, rows = scorecard.load(test)
                before = scorecard.proposals_per_base(rows, first_win - 1)
                after = scorecard.proposals_per_base(rows, first_win)
                for family, row in rows.items():
                    original = row["methods"]
                    early = before[family]["methods"]
                    late = after[family]["methods"]
                    self.assertIn("slot4", original)
                    self.assertNotIn("slot4", early)
                    self.assertNotIn("build6", late)
                    self.assertEqual(
                        late["preview6"]["wape"], original["steady6"]["wape"]
                    )
                    for unit in ("ns", "uJ"):
                        control = original["selective"][unit]
                        self.assertGreaterEqual(early["preview6"][unit], control)
                        self.assertLess(late["preview6"][unit], control)
                        self.assertEqual(original["selective"], late["selective"])
                with redirect_stdout(io.StringIO()) as out:
                    scorecard.show(test, None, "edit", True, True, proposals=first_win)
                view = out.getvalue()
                self.assertIn("Draft, six bytes", view)
                self.assertIn("one initial scan", view)
                self.assertNotIn("Cached", view)
                self.assertNotIn("Prepare and edit", view)
                self.assertEqual(
                    next(
                        x for x in view.splitlines() if x.startswith("Draft, six bytes")
                    ).count("100.0%"),
                    2,
                )

    def test_pareto_includes_setup_and_bad_counts_are_rejected(self):
        with redirect_stdout(io.StringIO()) as out:
            scorecard.show("live-small", None, "regular", False, False, pareto=True)
        self.assertIn("Proposals per base = 1.", out.getvalue())
        self.assertNotIn("Cached", out.getvalue())
        with self.assertRaisesRegex(ValueError, "positive"):
            scorecard.show("live-medium", None, "regular", False, False, proposals=0)
        with self.assertRaisesRegex(ValueError, "requires live-small"):
            scorecard.show("steady", None, "regular", False, False, proposals=2)

    def test_hangul_all_loops_preserve_error(self):
        for test in ("hangul", "hangul-sentences", "hangul-control"):
            _, runs = scorecard.load(test)
            for r in runs.values():
                values = r["methods"]
                for name in scorecard.EXTRA[test]:
                    if name != "selective":
                        self.assertEqual(
                            values[name]["wape"], values["separated"]["wape"]
                        )
            with redirect_stdout(io.StringIO()) as out:
                scorecard.show(test, None, "hangul", False, False)
            self.assertIn("Choose by final byte", out.getvalue())


if __name__ == "__main__":
    unittest.main()
