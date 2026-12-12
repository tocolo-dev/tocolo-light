"""Opt-in acquisition of the Kotlin test compiler. The library and build stay offline."""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

VERSION = "2.2.21"
ARCHIVE = f"kotlin-compiler-{VERSION}.zip"
URL = f"https://github.com/JetBrains/kotlin/releases/download/v{VERSION}/{ARCHIVE}"
SHA256 = "a623871f1cd9c938946948b70ef9170879f0758043885bbd30c32f024e511714"


def verify(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ARCHIVE
    if path.is_file():
        verify(path)
    else:
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            partial = Path(temp) / ARCHIVE
            subprocess.run(
                [
                    "curl", "--disable", "-fsSL", "--proto", "=https", "--proto-redir",
                    "=https", "--max-time", "120", "--retry", "2", "-o", partial, "--", URL,
                ],
                check=True,
            )
            verify(partial)
            partial.replace(path)
    print(f"Verified Kotlin {VERSION} at {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 bindings/jvm/fetch_kotlin.py DIRECTORY")
    fetch(Path(sys.argv[1]))
