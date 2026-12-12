"""Explicit, checksum-verified acquisition of KOTLIN."""

import sys
from pathlib import Path

from dependencies import KOTLIN

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 bindings/jvm/fetch_kotlin.py DIRECTORY")
    KOTLIN.provision(Path(sys.argv[1]))
