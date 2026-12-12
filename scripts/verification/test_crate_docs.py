"""The packed archive, not checkout files, is the source of truth for these links."""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from check_crate_docs import check


class CrateDocs(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Path(directory.name) / "sample.crate"
        self.content = {
            "README.md": (
                "[Catalog](docs/models.md#chat--text)\n"
                '<img srcset="docs/chart.svg 1x, docs/chart2.svg 2x">\n'
                "[External](https://example.com)\n```sh\n[fenced](missing.md)\n```"
            ),
            "docs/chart.svg": "",
            "docs/chart2.svg": "",
            "docs/models.md": "## Chat & Text\n[Study](studies/a.md)",
            "docs/coverage.md": "[Studies](studies/)",
            "docs/studies/a.md": "[Results](../evidence/score%20card.json)",
            "docs/evidence/score card.json": "{}",
        }

    def verify(self):
        with tarfile.open(self.archive, "w:gz") as stream:
            for name, text in self.content.items():
                entry = tarfile.TarInfo("tocolo-0.0.0/" + name)
                data = text.encode()
                entry.size = len(data)
                stream.addfile(entry, io.BytesIO(data))
        return check(self.archive)

    def test_local_files_and_headings(self):
        self.assertEqual(self.verify(), 6)

    def test_missing_page_fails_even_without_inbound_links(self):
        del self.content["docs/coverage.md"]
        with self.assertRaisesRegex(ValueError, "missing required documentation"):
            self.verify()

    def test_stale_anchor_is_not_satisfied_by_the_file(self):
        self.content["docs/models.md"] = "## Other"
        with self.assertRaisesRegex(ValueError, "missing heading"):
            self.verify()

    def test_missing_graphic_and_measurement_are_reported(self):
        del (
            self.content["docs/chart2.svg"],
            self.content["docs/evidence/score card.json"],
        )
        with self.assertRaises(ValueError) as seen:
            self.verify()
        self.assertIn("docs/chart2.svg", str(seen.exception))
        self.assertIn("../evidence/score%20card.json", str(seen.exception))

    def test_guides_and_translations_check_packaged_headings(self):
        self.content["docs/examples.md"] = "## Build\n[Tool](../scripts/build.py)"
        self.content["docs/i18n/README.ja.md"] = "[例](../examples.md#build)"
        self.content["llms.txt"] = "[Guide](docs/examples.md#build)"
        self.assertEqual(self.verify(), 8)
        self.content["docs/examples.md"] = "## Install"
        with self.assertRaises(ValueError) as seen:
            self.verify()
        self.assertIn("docs/i18n/README.ja.md", str(seen.exception))
        self.assertIn("llms.txt", str(seen.exception))

    def test_missing_guide_asset_is_reported(self):
        self.content["docs/benchmarks.md"] = '<img src="assets/missing.svg">'
        with self.assertRaisesRegex(ValueError, "assets/missing.svg"):
            self.verify()

    def test_root_links_cannot_escape_the_archive(self):
        self.content["README.md"] = "[external file](../README.md)"
        with self.assertRaisesRegex(ValueError, "missing file"):
            self.verify()
