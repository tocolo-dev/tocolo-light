"""Keep the performance comparison honest without a wall-clock assertion."""

import json
import statistics
import unittest
from unittest.mock import patch

import compare_clients as cc
from common import ROOT, sha

from scripts import build_readme_charts as charts


class Comparison(unittest.TestCase):
    def test_disagreement_refuses_a_timing(self):
        methods = {
            "tocolo": lambda: [1, 2],
            "peer": lambda: [2, 1],
            "other": lambda: [1, 2],
        }
        with (
            patch.object(
                cc, "timed", side_effect=AssertionError("measured bad counts")
            ),
            self.assertRaisesRegex(ValueError, "count mismatch for peer"),
        ):
            cc.compare(methods, 6)

    def test_every_method_has_equal_turns_at_each_position(self):
        methods = {name: lambda: [0, 1] for name in ("tocolo", "peer", "second")}
        order = []

        def timing(fn, repeats):
            order.append(fn)
            return 2_000_000

        with patch.object(cc, "timed", side_effect=timing):
            cc.compare(methods, 6)
        for i in range(3):
            self.assertCountEqual(order[3 + i :: 3], list(methods.values()) * 2)
        with self.assertRaises(ValueError):
            cc.compare(methods, 8)

    def test_archived_timings_reproduce_the_chart(self):
        report = json.loads(
            (ROOT / "docs/evidence/python-count-latency.json").read_bytes()
        )
        self.assertEqual(report["corpus_sha256"], sha(cc.CORPUS))
        corpus = json.loads(cc.CORPUS.read_bytes())
        self.assertEqual(report["inputs"], len(corpus))
        self.assertEqual(
            report["bytes"], sum(len(row["text"].encode()) for row in corpus)
        )
        self.assertEqual(report["threads"], 1)
        self.assertEqual(list(report["results"]), list(cc.MODELS))
        catalog = {r["id"]: r for r in cc.read(ROOT / "data/models.json")}
        pins = cc.read(ROOT / "data/artifacts.json")
        for name, result in report["results"].items():
            if repo := catalog[name].get("artifact"):
                self.assertEqual(result["tokenizer_sha256"], pins[repo]["sha256"])
            self.assertEqual(len(result["tokens"]), report["inputs"])
            self.assertEqual(len(result["samples_ns"]), 3)
            for method, samples in result["samples_ns"].items():
                self.assertEqual(len(samples), report["rounds"])
                self.assertGreater(min(samples), 0)
                self.assertEqual(
                    statistics.median(samples), result["median_ns"][method]
                )
        self.assertIn(
            charts.comparison_table(),
            (ROOT / "docs/benchmarks.md").read_text(encoding="utf-8"),
        )
        for theme in charts.THEMES:
            for stem, build in (
                ("architecture", charts.build_architecture),
                ("python-count", charts.build_latency),
            ):
                self.assertEqual(
                    (charts.ASSETS / f"{stem}-{theme}.svg").read_text(encoding="utf-8"),
                    build(theme),
                )
