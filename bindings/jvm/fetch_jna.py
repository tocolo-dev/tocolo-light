"""Explicit, checksum-verified acquisition of JNA."""

import sys
from pathlib import Path

from dependencies import JNA

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 bindings/jvm/fetch_jna.py DIRECTORY")
    JNA.provision(Path(sys.argv[1]))
