"""Pinned build/test inputs. Only provision() may download files."""

import hashlib
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Artifact:
    url: str
    digest: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]

    def verify(self, directory: Path):
        path = directory / self.name
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != self.digest:
                raise ValueError(f"Unexpected SHA-256 for {path}")
        return path.resolve(strict=True)

    def provision(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / self.name
        if not path.is_file():
            with tempfile.TemporaryDirectory(dir=directory) as temp:
                partial = Path(temp) / self.name
                subprocess.run(
                    [
                        "curl",
                        "--disable",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--proto-redir",
                        "=https",
                        "--max-time",
                        "120",
                        "--retry",
                        "2",
                        "-o",
                        partial,
                        "--",
                        self.url,
                    ],
                    check=True,
                )
                self.verify(Path(temp))
                partial.replace(path)
        print(f"Verified {self.verify(directory)}")


KOTLIN = Artifact(
    "https://github.com/JetBrains/kotlin/releases/download/v2.2.21/kotlin-compiler-2.2.21.zip",
    "a623871f1cd9c938946948b70ef9170879f0758043885bbd30c32f024e511714",
)
JNA = Artifact(
    "https://repo.maven.apache.org/maven2/net/java/dev/jna/jna-jpms/5.19.1/jna-jpms-5.19.1.jar",
    "e97c386ab443531e93b354d561fd61e553ceba5909c156f9c6f19647763f2485",
)
