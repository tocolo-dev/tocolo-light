"""A cached build dependency must be verified even when downloads are disabled."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from common import ROOT


class JvmBuild(unittest.TestCase):
    def test_corrupt_jna_rejected_before_compilation(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            scripts = ROOT / "bindings/jvm"
            name = runpy.run_path(str(scripts / "dependencies.py"))["JNA"].name
            (work / name).write_bytes(b"not a JAR")
            result = subprocess.run(
                [sys.executable, scripts / "build.py", "--jna", work, "--out", "out"],
                cwd=work,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unexpected SHA-256", result.stderr)
            self.assertFalse((work / "out").exists())
