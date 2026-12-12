import json
import tempfile
import unittest
from pathlib import Path

from scripts.calibrate import records


class CalibrationInputs(unittest.TestCase):
    def test_preserve_unicode_separators_inside_json_strings(self):
        rows = [
            {"text": "서울\u0085부산\u2028광주\u2029대전", "tokens": 12},
            {"text": "한국어\n\u1100\u1161\u11a8", "tokens": 4},
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "train.jsonl"
            lines = [json.dumps(r, ensure_ascii=False).encode() for r in rows]
            path.write_bytes(b"\r\n\r\n".join(lines))
            self.assertEqual(list(records(path)), rows)
            for bad in [
                b'{"tokens":',
                b'{"text":"", "tokens":true}',
                b'{"text":"", "tokens":18446744073709551616}',
            ]:
                path.write_bytes(lines[0] + b"\n" + bad)
                with self.assertRaisesRegex(ValueError, "train.jsonl:2:"):
                    list(records(path))
