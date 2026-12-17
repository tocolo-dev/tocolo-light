"""Build and audit the private Rust candidate catalog, one source ZIP per family."""

import argparse
import json
import zipfile
from pathlib import Path

import preview_archive
from boundary_count import EXACT
from energy import digest, put
from panel_references import model
from profiles import PROFILES, ROOT

DIR = ROOT / "dist/research"
CATALOG = DIR / "candidates.json"
INDEX = DIR / "CANDIDATES.md"


def verify(i):
    family = PROFILES[i][0]
    path = DIR / f"tocolo-light-candidate-{family}.zip"
    checksum = digest(path)
    if path.with_suffix(".zip.sha256").read_text() != f"{checksum}  {path.name}\n":
        raise ValueError(f"Checksum mismatch for {family}")
    files = preview_archive.contents(i, candidate=True)
    assert files["src/family.txt"] == family.encode()
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted("package/" + p for p in files)
        for name, content in files.items():
            assert z.read("package/" + name) == content, (family, name)
        compressed = sum(
            row.compress_size
            for row in z.infolist()
            if row.filename.startswith("package/src/")
        )
    return {
        "family": family,
        "example_model": model(i),
        "archive": path.name,
        "sha256": checksum,
        "bytes": path.stat().st_size,
        "unpacked_bytes": sum(map(len, files.values())),
        "compressed_candidate_source_bytes": compressed,
    }


def index(rows):
    template = """# Tocolo Light private Rust candidates

Choose one family for your application. Each archive includes Rust source,
its own parameters, the CLI and a library example. The candidate has
two modes. Fast minimizes time per call and Balanced spends more time
to improve accuracy on varied input. Both estimate raw tokens. Use the
actual tokenizer when an estimate could cause a context overflow.

## Try the o200k version

Run from this directory on macOS. All archives extract into a folder
named `package`, so use a separate location for each one.

```sh
shasum -a 256 -c tocolo-light-candidate-o200k.zip.sha256
unzip -q tocolo-light-candidate-o200k.zip -d o200k
cd o200k/package
cargo test --workspace --offline --locked --release
cargo build --release --offline --locked
printf '%s' 'Please summarize this report and list three next steps for me.' | target/release/light-preview --fast
```

The example prints a JSON estimate of 12 tokens. Omit `--fast` for
Balanced. For Rust imports see `consumer.rs` and the package README.
GPT-4o and GPT-5.5 both resolve to o200k in this build. Every row
below is a separate calibration. The names are pinned examples for
offline counting. These are local experiments for internal testing.

| Family | Example model | Source ZIP | SHA-256 file |
| --- | --- | ---: | --- |
"""
    lines = [
        f"| `{row['family']}` | `{row['example_model']}` | "
        f"[{row['bytes'] / 2**20:.2f} MiB]({row['archive']}) | "
        f"[Check]({row['archive']}.sha256) |"
        for row in rows
    ]
    return (template + "\n".join(lines) + "\n").encode()


def write(path: Path, content: bytes, check: bool):
    if check:
        if path.read_bytes() != content:
            raise ValueError("Stale " + path.name)
    else:
        put(path, content)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "index", "check"))
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    rows = []
    for i in EXACT:
        if args.action == "build":
            preview_archive.archive(i, candidate=True)
        rows.append(verify(i))
    assert len({row["archive"] for row in rows}) == len(EXACT)
    check = args.action == "check"
    write(CATALOG, (json.dumps(rows, indent=2) + "\n").encode(), check)
    write(INDEX, index(rows), check)
    print("Verified", len(rows), "private Rust archives")


if __name__ == "__main__":
    main()
