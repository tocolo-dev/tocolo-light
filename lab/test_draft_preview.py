"""Exercise draft preparation with a tiny local ZIP and no calibration data."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import draft_preview as draft


class TestDraftPreview(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.output = self.base / "prepared"
        self.index = self.base / "index.json"
        self.archive = self.base / "selective/tocolo-light-selective-o200k.zip"
        self.archive.parent.mkdir()
        change = patch.multiple(draft, BASE=self.base, INDEX=self.index)
        change.start()
        self.addCleanup(change.stop)

    def package(self, extra=None):
        files = {
            "Cargo.toml": b"publish = false",
            "src/family.txt": b"o200k",
            "src/lib.rs": b"#[cfg(test)]",
            "src/revised.rs": b"// base\n",
            "light/src/v2/fold.rs": b"#[cfg(test)]",
            "README.md": b"# Preview\n",
        }
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, data in (files | (extra or {})).items():
                z.writestr(f"package/{name}", data)
        row = {
            "family": "o200k",
            "archive": self.archive.name,
            "sha256": draft.digest(self.archive),
        }
        self.index.write_text(json.dumps({"archives": [row]}))
        return row["sha256"]

    def test_fresh_source_only(self):
        before = self.package()
        files = draft.contents("o200k")
        draft.materialize(self.output, files)
        draft.materialize(self.output, files, check=True)
        self.assertEqual(before, draft.digest(self.archive))
        self.assertIn("examples/light-edit.rs", files)
        self.assertIn(b"pub mod steady;", files["light/src/v2/fold.rs"])
        self.assertIn(b"pub use preview::draft_api", files["src/lib.rs"])
        self.assertTrue(files["src/revised.rs"].startswith(b"// base\n"))
        with self.assertRaises(FileExistsError):
            draft.materialize(self.output, files)
        (self.output / "src/lib.rs").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Unexpected contents"):
            draft.materialize(self.output, files, check=True)

    def test_verify_source_before_writing(self):
        self.package()
        self.archive.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "Invalid Selective archive"):
            draft.contents("o200k")
        for extra in [
            {"../outside": b""},
            {"src/family.txt": b"llama4"},
            {"Cargo.toml": b"publish = true"},
            {"src/lib.rs": b"unexpected source"},
        ]:
            with self.subTest(extra=extra):
                self.package(extra)
                with self.assertRaises(ValueError):
                    draft.materialize(self.output, draft.contents("o200k"))
                self.assertFalse(self.output.exists())
                self.assertFalse((self.base / "outside").exists())
