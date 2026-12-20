"""Synthetic load traces exercise the acceptance criteria without using psutil."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import quiet


class LoadGuardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trace.jsonl"
        self.path.touch()
        self.gate = quiet.Gate(self.path)
        self.addCleanup(self.gate.file.close)
        self.gate.rows = [[i / 4, 18, 0.05, 0, 0, 0.0] for i in range(17)]

    def check(self):
        return self.gate.check(0.1, 3.9, quiet.LIMIT, measuring=True)

    def test_rejects_builder_or_tocolo_test_even_on_quiet_machine(self):
        self.assertEqual(self.check()["samples"], 17)
        for field in (3, 4):
            self.gate.rows[6][field] = 1
            self.assertIsNone(self.check())
            self.gate.rows[6][field] = 0

    def test_measures_worker_separately_only_after_startup(self):
        self.gate.rows[3][2] = 0.77
        self.assertIsNone(self.check())
        self.gate.rows[3][5] = 0.72
        self.assertIsNotNone(self.check())
        self.assertIsNone(self.gate.check(0.1, 3.9, quiet.PRE))
        self.gate.rows[3][5] = 0.48
        self.assertIsNone(self.check())

    def test_missing_samples_fail_closed(self):
        rows = self.gate.rows
        for broken in (rows[1:], rows[:-1], rows[:6] + rows[8:]):
            self.gate.rows = broken
            self.assertIsNone(self.check())

    def test_partial_write_is_retried_and_stale_trace_rejected(self):
        self.gate.rows = []
        data = json.dumps([101, 18, 0.02, 0, 0, 0])
        with self.path.open("a") as f:
            f.write(data)
        with patch("quiet.time.monotonic", return_value=101.2):
            self.assertRaises(RuntimeError, self.gate.read)
            with self.path.open("a") as f:
                f.write("\n")
            self.gate.read()
            self.assertEqual(len(self.gate.rows), 1)
        with patch("quiet.time.monotonic", return_value=109):
            self.assertRaises(RuntimeError, self.gate.read)

    def test_discard_loses_all_of_the_first_result(self):
        counts = iter((99, 33))
        with (
            patch.object(self.gate, "ready", return_value={"peak": 0.01}),
            patch.object(self.gate, "complete", side_effect=[None, {"peak": 0.11}]),
        ):
            result = self.gate.run(lambda: {"value": next(counts)})
        self.assertEqual(result["value"], 33)
        self.assertEqual(result["load"]["discarded"], 1)

    def test_replay_distinguishes_history_from_live_and_keeps_gaps(self):
        rows = self.gate.rows
        older = self.path.with_name("older.jsonl")
        older.write_text("".join(json.dumps(r) + "\n" for r in rows[:5]))
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows[8:]) + "[")
        with patch.dict("os.environ", MONITOR_HISTORY="older"):
            self.assertEqual(quiet.trace(self.path, live_only=True), rows[8:])
            self.gate.rows = quiet.trace(self.path)
            self.assertEqual(self.gate.rows, rows[:5] + rows[8:])
            self.assertIsNone(self.check())
            for bad in ([], rows[6:9], [rows[3], rows[2]]):
                older.write_text("".join(json.dumps(r) + "\n" for r in bad))
                with self.assertRaises(ValueError):
                    quiet.trace(self.path)


if __name__ == "__main__":
    unittest.main()
