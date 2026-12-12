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
            (package / "lexcount.js").write_bytes(b"glue")
            engine = package / "lexcount_bg.wasm"
            engine.write_bytes(b"engine v1")
            dest = root / "site"
            assets = stage(ROOT / "site", dest, package)
            self.assertEqual(
                gzip.decompress((dest / assets["gzip"]).read_bytes()),
                engine.read_bytes(),
            )
            self.assertEqual((dest / assets["wasm"]).read_bytes(), engine.read_bytes())
            for name in ("LICENSE", "NOTICE"):
                self.assertEqual(
                    (dest / (name + ".txt")).read_bytes(), (ROOT / name).read_bytes()
                )
            with self.assertRaises(ValueError):
                stage(ROOT / "site", dest, package)
            engine.write_bytes(b"engine v2")
            changed = stage(ROOT / "site", root / "changed", package)
            self.assertEqual(changed["tables"], assets["tables"])
            self.assertEqual(changed["glue"], assets["glue"])
            for name in ("wasm", "gzip"):
                self.assertNotEqual(changed[name], assets[name])
