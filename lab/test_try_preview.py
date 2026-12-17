"""Verify the local comparison without requiring a lab cache."""

import contextlib
import io
import json
import unittest
from unittest.mock import patch

import try_preview as tool


class TryPreviewTest(unittest.TestCase):
    def test_invalid(self):
        with self.assertRaisesRegex(ValueError, "UTF-8 at byte 3"):
            tool.compare(0, b"hi \xff")
        with (
            patch.object(
                tool.preview,
                "filenames",
                return_value={"x": tool.ROOT / "Cargo.toml/none"},
            ),
            self.assertRaisesRegex(ValueError, "preview parameters"),
        ):
            tool.compare(0, b"abc")

    @patch.object(
        tool.preview, "filenames", return_value={"x": tool.ROOT / "Cargo.toml"}
    )
    @patch.object(tool.audit_runner, "predict")
    def test_counts(self, predict, _files):
        src = "a,\0b🙂\n"
        predictions = {k: (i + 1,) for i, k in enumerate(tool.audit_runner.OPS)}
        predict.return_value = predictions, []
        row = tool.compare(0, src.encode())
        predict.assert_called_once_with(0, [src])
        self.assertEqual(row["family"], "o200k")
        self.assertEqual(row["characters"], 6)
        self.assertEqual(row["utf8_bytes"], 9)
        self.assertNotIn("reference", row)
        self.assertNotIn("🙂", json.dumps(row, ensure_ascii=False))
        self.assertEqual(list(row["estimates"]), list(tool.LABELS))
        for ref, col in ((None, ""), (2, "50.00%"), (0, "—")):
            if ref is not None:
                row["reference"] = ref
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                tool.display(row)
            rendered = out.getvalue()
            self.assertIn(col, rendered)
            self.assertEqual("Tocolo counted" in rendered, ref is not None)
            self.assertNotIn("🙂", rendered)
        with patch.object(tool.preview, "verify") as verify:
            newer = tool.compare(0, src.encode(), revised=True)
            verify.assert_called_once_with(0, revised=True)
            predict.assert_called_with(0, [src], prefix="technical")
            self.assertEqual(newer["calibration"], "revised")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                tool.display(newer)
            self.assertIn("Revised Balanced", out.getvalue())


if __name__ == "__main__":
    unittest.main()
