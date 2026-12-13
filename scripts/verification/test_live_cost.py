"""Offline checks for interrupted, failed and legacy usage receipts."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import validate_live as live
from scripts.verification.test_live import Local, lookup, plan


class CostReceipts(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.dict("sys.modules", {"tocolo": SimpleNamespace(model_info=lookup)})
        )
        self.enterContext(patch.object(live, "http_json", side_effect=AssertionError))
        self.report, _ = plan()
        self.charged = dict(
            self.report["plan"][0],
            live_tokens=7,
            completion_tokens=1,
            served="openai/gpt-4o",
            cost_usd="0.00003",
        )

    def test_journal_only_reserves_attempted_calls(self):
        report = dict(self.report, status="running")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            live.write(path, report)
            journal = path.with_name("run.json.pending")
            pending = {"pending": 0}
            for entries, charged, missing, index in (
                ([pending], None, 1, 0),
                ([pending, self.charged], "0.00003", 0, None),
                ([pending, self.charged, {"pending": 1}], "0.00003", 1, 1),
            ):
                journal.write_text("".join(json.dumps(row) + "\n" for row in entries))
                receipt = live.read_receipt(path)
                reserve = "0" if index is None else report["plan"][index]["reserved_usd"]
                for result in (receipt, live.replay(receipt, None, Local)):
                    self.assertEqual(result["reported_cost_usd"], charged)
                    self.assertEqual(result["missing_cost_receipts"], missing)
                    self.assertEqual(result["unconfirmed_reserve_usd"], reserve)

    def test_charged_failure_and_inconsistent_costs(self):
        failed = dict(self.report["plan"][1], error=400, cost_usd="0.00004")
        report = dict(self.report, status="partial", results=[self.charged, failed])
        replay = live.replay(report, None, Local)
        self.assertEqual(replay["reported_cost_usd"], "0.00007")
        self.assertEqual(replay["missing_cost_receipts"], 0)
        for change in (
            {"reported_cost_usd": "0"},
            {"missing_cost_receipts": 1},
            {"missing_cost_receipts": False},
            {"unconfirmed_reserve_usd": "0.1"},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "cost|reserve"),
            ):
                live.validated_results(report | change)
        failed["cost_usd"] = "NaN"
        with self.assertRaises(ValueError):
            live.validated_results(report)

    def test_direct_counts_do_not_infer_any_route_charge(self):
        for provider in ("gemini", "anthropic"):
            self.assertEqual(live.cost_summary({"provider": provider}), {})
