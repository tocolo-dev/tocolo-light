"""Pinned source readers. Treat all source code as text, never execute it."""

import hashlib
import tarfile

from profiles import ROOT

CODE = ROOT / "target/experiments/code"


def files(name, digest):
    path = CODE / name
    if path.is_dir():
        # Only the .py files within the specified wheel's package directory.
        sources = []
        h = hashlib.sha256()
        for f in sorted(path.rglob("*.py")):
            rel = f.relative_to(path).as_posix()
            data = f.read_bytes()
            h.update(rel.encode() + b"\0" + data + b"\0")
            sources.append((rel, data))
        if h.hexdigest() != digest:
            raise ValueError(f"Check the source tree of {name}")
        for rel, data in sources:
            yield rel, data.decode()
    else:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Check the archive {name}")
        with tarfile.open(path) as arc:
            for f in sorted(arc, key=lambda f: f.name):
                if f.isfile() and f.name.endswith(
                    (".d.ts", ".ts", ".js", ".rs", ".md")
                ):
                    yield f.name, arc.extractfile(f).read().decode()
