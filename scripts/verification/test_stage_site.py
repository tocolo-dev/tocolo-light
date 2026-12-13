import gzip
import tempfile
import unittest
from pathlib import Path

from stage_site import ROOT, stage


class StageSite(unittest.TestCase):
    def test_only_affected_assets_change_and_notices_ship(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "pkg"
            package.mkdir()
            (package / "tocolo.js").write_bytes(b"glue")
            engine = package / "tocolo_bg.wasm"
            engine.write_bytes(b"engine v1")
            dest = root / "site"
            notices = package / "THIRD_PARTY.txt"
            notices.write_bytes((ROOT / "NOTICE").read_bytes())
            with self.assertRaisesRegex(ValueError, "incomplete site notices"):
                stage(ROOT / "site", dest, package)
            self.assertFalse(dest.exists())
            notices.write_bytes(
                notices.read_bytes()
                + (ROOT / "docs/licenses/openai-tiktoken.txt").read_bytes()
                + (ROOT / "docs/licenses/tiktoken-rs.txt").read_bytes()
                + b"dependency license"
            )
            assets = stage(ROOT / "site", dest, package)
            self.assertEqual(
                gzip.decompress((dest / assets["gzip"]).read_bytes()),
                engine.read_bytes(),
            )
            self.assertEqual((dest / assets["wasm"]).read_bytes(), engine.read_bytes())
            self.assertEqual(
                (dest / "LICENSE.txt").read_bytes(), (ROOT / "LICENSE").read_bytes()
            )
            self.assertEqual(
                (dest / "NOTICE.txt").read_text(encoding="utf-8"),
                notices.read_text(encoding="utf-8"),
            )
            self.assertIn('href="./NOTICE.txt"', (dest / "index.html").read_text())
            self.assertIn('href="./LICENSE.txt"', (dest / "index.html").read_text())
            self.assertNotIn('data-repo="LICENSE"', (dest / "index.html").read_text())
            with self.assertRaises(ValueError):
                stage(ROOT / "site", dest, package)
            linked = root / "linked"
            stage(
                ROOT / "site",
                linked,
                package,
                repo_url="https://github.com/example/tocolo/",
                rev="abc1234",
            )
            linked_html = (linked / "index.html").read_text()
            self.assertNotIn("data-repo=", linked_html)
            self.assertIn('href="https://github.com/example/tocolo"', linked_html)
            self.assertIn(
                'href="https://github.com/example/tocolo/blob/abc1234/LICENSE"',
                linked_html,
            )
            engine.write_bytes(b"engine v2")
            changed = stage(ROOT / "site", root / "changed", package)
            self.assertEqual(changed["tables"], assets["tables"])
            self.assertEqual(changed["glue"], assets["glue"])
            for name in ("wasm", "gzip"):
                self.assertNotEqual(changed[name], assets[name])
