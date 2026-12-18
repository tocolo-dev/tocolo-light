"""Assemble a private Rust draft example from an existing verified Selective ZIP."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

LAB = Path(__file__).resolve().parent
ROOT = LAB.parent
DOCS = ROOT / "docs"
INDEX = DOCS / "selective-archives.json"
BASE = ROOT / "dist/research"
RELEASE = BASE / "draft"
ACCESS = b"""
pub mod steady;

impl Scan<Delta<'_>> {
    /// Prepare all windows with both starting alignments.
    pub fn draft_both<'m, 's, const W: usize>(&'m self, s: &'s str) -> steady::Draft<'m, 's, W> {
        const { assert!(W == 4 || W == 6) }
        self.lookup.draft::<W>(s)
    }
}
"""
READ_ME = """
## Preview an edit

This private extension adds `Estimator::draft` and `Estimator::estimate_steady`.
These read the full input, use both byte alignments and reuse the existing
six-byte tables. To use four bytes of context per position, use
`draft_fast` and `estimate_steady_fast`, or pass `--fast` before
the byte range. Every result is a raw-text estimate.

```sh
printf '%s' 'Please send an invoice.' | cargo run --release --locked --offline --example light-edit -- 15 22 'itemized invoice'
```

The arguments are a starting UTF-8 byte offset, an exclusive ending offset
and a replacement. The example reads the entire original from standard
input. Use the Rust API for private replacements and to reuse the initial
scan. Each proposal applies to the original base.

```rust
use tocolo_light_preview::{Estimator, FAMILY};
let model = Estimator::new(FAMILY).unwrap();
let source = String::from("A blue sky");
let base = model.draft(&source);
let slot = base.slot(2..6).unwrap();
assert_eq!(slot.tokens("clear"),base.preview(2..6,"clear"));
assert_eq!(slot.tokens("clear"),Some(model.estimate_steady("A clear sky").tokens));
```

One slot retains up to five bytes per side. Keep those bytes private.
A committed edit needs a new base. Fast, Balanced, Selective, media
and streaming retain their previous behavior.
"""


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
        return h.hexdigest()


def catalog():
    return {item["family"]: item for item in json.loads(INDEX.read_bytes())["archives"]}


def contents(family):
    row = catalog()[family]
    archive = BASE / "selective" / f"tocolo-light-selective-{family}.zip"
    if archive.name != row["archive"] or digest(archive) != row["sha256"]:
        raise ValueError(f"Invalid Selective archive for {family}")
    files = {}
    with zipfile.ZipFile(archive) as z:
        for key in z.namelist():
            path = PurePosixPath(key)
            if (
                not key.startswith("package/")
                or ".." in path.parts
                or "\\" in key
                or path.as_posix() != key
            ):
                raise ValueError("Invalid source path")
            relative = path.relative_to("package").as_posix()
            if relative in files:
                raise ValueError("Duplicate source path")
            files[relative] = z.read(key)
    if (
        files["src/family.txt"] != family.encode()
        or b"publish = false" not in files["Cargo.toml"]
    ):
        raise ValueError("Family or private package marker changed")
    files["light/src/v2/fold/steady.rs"] = (LAB / "steady.rs").read_bytes()
    files["src/draft_api.rs"] = (LAB / "draft_api.rs").read_bytes()
    files["src/revised.rs"] += b'\n#[path = "draft_api.rs"]\npub mod draft_api;\n'
    files["examples/light-edit.rs"] = (LAB / "draft_example.rs").read_bytes()
    for path, body in [
        ("light/src/v2/fold.rs", ACCESS),
        ("src/lib.rs", b"pub use preview::draft_api::{Draft, Slot};\n"),
    ]:
        marker = b"#[cfg(test)]"
        if marker not in files[path]:
            raise ValueError(f"Missing module boundary in {path}")
        files[path] = files[path].replace(marker, body + b"\n" + marker, 1)
    files["README.md"] += READ_ME.encode()
    return files


def materialize(root, files, check=False):
    if not check:
        root.mkdir(exist_ok=False, parents=True)
    for name, data in files.items():
        destination = root / name
        if check:
            if destination.read_bytes() != data:
                raise ValueError(f"Unexpected contents at {destination}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as f:
                f.write(data)


def exercise(exe, name):
    def invoke(a, b, value, data, ok, fast=False):
        flags = ["--fast"] if fast else []
        call = subprocess.run(
            [exe, *flags, str(a), str(b), value],
            input=data,
            capture_output=True,
            check=False,
        )
        if not ok:
            assert call.returncode == 2 and not call.stdout
            return None
        assert call.returncode == 0 and not call.stderr
        result = json.loads(call.stdout)
        size = len(data) - b + a + len(value.encode())
        assert result["family"] == name and result["quality"] == "estimate"
        mode = "steady-fast" if fast else "steady"
        assert (
            result["mode"] == mode
            and result["method"] == "light-revised-machine-" + mode
        )
        assert result["total_bytes"] == result["sampled_bytes"] == size
        assert not result["sampled"]
        assert int(size > 0) <= result["tokens"] <= size
        assert result["tokens"] - result["original_tokens"] == result["change"]
        return result

    text = "🚲 and café".encode()
    before = invoke(0, 4, "Tea", text, True)
    after = invoke(0, 0, "", "Tea and café".encode(), True)
    assert before["tokens"] == after["tokens"]
    assert (
        invoke(0, 4, "Tea", text, True, True)["tokens"]
        == invoke(0, 0, "", "Tea and café".encode(), True, True)["tokens"]
    )
    assert invoke(0, len(text), "", text, True)["tokens"] == 0
    assert invoke(0, 0, "ö", b"", True)["original_tokens"] == 0
    for a, b, s in [
        (2, 4, text),
        (4, 0, text),
        (0, len(text) + 1, text),
        (0, 1, b"\xff"),
        ("x", 0, text),
    ]:
        invoke(a, b, "", s, False)


def feed(exe, row, i, texts, info):
    import steady_benchmark as suite
    from language_report import read_predictions

    name = row["family"]
    group = "edits"
    table = info["parameters"][name]
    pred = read_predictions(
        suite.DIR / f"edits-{i}.bin",
        suite.OPS,
        table,
        info["inputs"][group],
        len(texts),
    )
    columns = [
        suite.OPS.index(k)
        for k in ("next_fast", "next_balanced", "selective", "steady6", "steady4")
    ]
    expected = pred[columns].T
    payload = bytearray(struct.pack("<I", len(texts) // 6))
    for data, counts in zip(texts, expected, strict=True):
        payload += struct.pack("<I", len(data))
        payload += data
        payload += struct.pack("<IIIII", *counts)
    result = subprocess.check_output([exe, row["example_model"]], input=payload)
    assert result.decode().strip() == f"{name} {len(texts) // 6}"


def check_or_write(path, raw, check):
    if check:
        assert path.read_bytes() == raw
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


def audit(check):
    import steady_benchmark as suite
    import steady_report
    from boundary_report import export
    from profiles import PROFILES

    info = suite.check_frozen()
    report = json.loads(steady_report.REPORT.read_bytes())
    assert all(report[k] == v for k, v in info.items())
    receipt = suite.DIR / "audit-edits.json"
    assert digest(receipt) == report["test"]["audit"]
    hashes = json.loads(receipt.read_bytes())["files"]
    assert all(hashes[k] == sha for k, sha in steady_report.receipt("edits").items())
    texts = [s.encode() for s in json.loads(suite.edits.INPUT.read_bytes())]
    assert (
        len(texts) % 6 == 0 and len(texts) == report["test"]["groups"]["edits"]["texts"]
    )
    index = catalog()
    assert set(index) == {PROFILES[i][0] for i in suite.EXACT}
    result = {
        "selective_index": digest(INDEX),
        "steady_report": digest(steady_report.REPORT),
        "source": {
            k: digest(LAB / k)
            for k in (
                "draft_preview.py",
                "draft_api.rs",
                "draft_example.rs",
                "draft_consumer.rs",
                "steady.rs",
            )
        },
        "per_family": {"texts": len(texts), "proposals": len(texts) // 6 * 24},
        "families": {},
    }
    listing = [
        "# Local draft examples",
        "",
        "These are private builds for this Mac. Run from the Light repository root.",
        "",
        "```sh",
        "printf '%s' 'A blue sky' | dist/research/draft/bin/light-edit-o200k 2 6 clear",
        "```",
        "",
        "The two offsets are UTF-8 bytes. The end is exclusive. Each call includes CLI startup and a full initial scan.",
        "",
        "| Family | Local binary |",
        "| --- | --- |",
    ]
    sums = []
    for i in suite.EXACT:
        family = PROFILES[i][0]
        print(family, flush=True)
        files = contents(family)
        files["examples/replay.rs"] = (LAB / "draft_consumer.rs").read_bytes()
        contents_hash = hashlib.sha256(
            json.dumps(
                {k: hashlib.sha256(data).hexdigest() for k, data in files.items()},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        folder = suite.DIR / "examples" / family / contents_hash[:16]
        materialize(folder, files, check=check or folder.exists())
        if not check:
            for cmd in (["test", "--lib"], ["build", "--examples"]):
                subprocess.run(
                    ["cargo", *cmd, "--release", "--offline", "--locked"],
                    check=True,
                    cwd=folder,
                )
            if i == 0:
                subprocess.run(
                    [
                        "cargo",
                        "check",
                        "--release",
                        "--lib",
                        "--target",
                        "wasm32-unknown-unknown",
                        "--offline",
                        "--locked",
                    ],
                    check=True,
                    cwd=folder,
                )
        out = folder / "target/release/examples"
        demo = RELEASE / "bin" / f"light-edit-{family}"
        check_or_write(demo, (out / "light-edit").read_bytes(), check)
        if not check:
            os.chmod(demo, 0o755)
        assert os.access(demo, os.X_OK)
        exercise(demo, family)
        feed(out / "replay", index[family], i, texts, info)
        result["families"][family] = {
            "parent": index[family]["sha256"],
            "inputs": contents_hash,
            "program": demo.name,
            "binary": digest(demo),
            "bytes": demo.stat().st_size,
        }
        sums.append(f"{digest(demo)}  {demo.name}")
        listing.append(f"| {family} | [{demo.name}](bin/{demo.name}) |")
    for path, lines in (
        (RELEASE / "bin/SHA256SUMS", sums),
        (RELEASE / "LOCAL.md", listing),
    ):
        check_or_write(path, ("\n".join(lines) + "\n").encode(), check)
    export(DOCS / "draft-check.json", result, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser(
        "prepare", help="Write a fresh, private Rust source directory"
    )
    prepare.add_argument("family", choices=sorted(catalog()))
    prepare.add_argument("destination", type=Path)
    check = commands.add_parser(
        "audit", help="Verify the local builds and frozen predictions"
    )
    check.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.action == "prepare":
        materialize(args.destination, contents(args.family))
    else:
        audit(args.check)
