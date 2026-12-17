"""Build an additional opt-in Rust experiment using the verified candidate files."""

import argparse
import json
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

import machine_preview
import policy_benchmark as policy
import preview
import preview_archive as archive
import preview_catalog as catalog
from boundary_count import EXACT
from boundary_report import export
from energy import digest, put
from language_report import read_predictions
from panel_references import model
from profiles import PROFILES, ROOT

DIR = catalog.DIR / "selective"
REPORT = ROOT / "docs/selective-archives.json"
CLIENT = ROOT / "lab/selective_consumer.rs"
GROUPS = ("everyday", "longform", "documents", "confirm", "syntax")
API = """## Selective experiment

The default remains Balanced. Pass `--selective` for an estimate that
applies additional corrections to only a quarter of the 32-byte windows
on sampled long texts. On complete inputs it uses the existing short
policies. Use `--fast`, `--selective` or `--stream` separately.

```sh
printf '%s' 'Please summarize this report and list three next steps for me.' | target/release/light-preview --selective
```

Call `counter.selective_tokens(text)` for a bare count or
`counter.estimate_selective(text)` for a count with metadata.
The interior budget is 4 KiB, increasing to 8 KiB at 32 KiB of input
and 16 KiB at 128 KiB. Sampling metadata excludes lookaround and
reports complete coverage when endpoint processing covers the last
few bytes. These are local raw-text estimates. Use an exact count
before enforcing a hard token limit.
"""


def contents(i):
    family = PROFILES[i][0]
    original = catalog.verify(i)
    manifest = json.loads((ROOT / "docs/archive-check.json").read_bytes())
    assert original["sha256"] == manifest["cases"][family]["archive"]
    files = archive.contents(i, candidate=True)

    def change(path, old, new):
        raw = files[path].decode()
        assert raw.count(old) == 1, (path, old)
        files[path] = raw.replace(old, new).encode()

    # The original package is unchanged. Give its enclosing module access
    # to the already-borrowed 17 MiB Fast table, sharing it across policies.
    change(
        "src/preview.rs",
        "    fixed: Corrected<'a>,",
        "    pub(super) fixed: Corrected<'a>,",
    )
    files["src/revised.rs"] += b'\n#[path = "selective.rs"]\nmod selective;\n'
    files["src/selective.rs"] = (ROOT / "lab/selective.rs").read_bytes()
    files["light/src/v2/fold.rs"] += b"\nmod multirate;\n"
    files["light/src/v2/fold/multirate.rs"] = (ROOT / "lab/multirate.rs").read_bytes()
    path = "src/main.rs"
    change(path, "--fast | --stream", "--fast | --selective | --stream")
    change(
        path,
        "    let mut stream = false;",
        "    let mut stream = false;\n    let mut selective = false;",
    )
    change(
        path,
        '            "--fast" if !stream && mode == Mode::Balanced => mode = Mode::Fast,',
        """            "--fast" if !stream && !selective && mode == Mode::Balanced => mode = Mode::Fast,
            "--selective" if !stream && !selective && mode == Mode::Balanced => selective = true,""",
    )
    change(
        path,
        '"--stream" if mode == Mode::Balanced && !stream',
        '"--stream" if mode == Mode::Balanced && !stream && !selective',
    )
    change(
        path,
        "        emit(&mut output, estimator.estimate(&s, mode), media)?;",
        """        let result = if selective {
            estimator.estimate_selective(&s)
        } else {
            estimator.estimate(&s, mode)
        };
        emit(&mut output, result, media)?;""",
    )
    change(
        "README.md",
        "The two counting modes share integer calibration tables.",
        "The scoring methods share integer calibration tables.",
    )
    files["README.md"] += ("\n" + API).encode()
    change(
        "consumer.rs",
        "    let mut stream = c.session();",
        """    let selected = c.estimate_selective(s);
    assert_eq!(selected.tokens, c.selective_tokens(s));
    assert_eq!(selected.mode, "selective");
    let mut stream = c.session();""",
    )
    return files


def payload(i, g, snapshot):
    files = policy.paths(g)
    texts = [s for p in files for s in json.loads(p.read_bytes())]
    table = snapshot["parameters"][PROFILES[i][0]]
    predictions = read_predictions(
        policy.DIR / f"{g}-{i}.bin",
        policy.OPS,
        table,
        {p.name: digest(p) for p in files},
        len(texts),
    )
    targets = predictions[
        [policy.OPS.index(k) for k in ("next_fast", "next_balanced", "selective")]
    ]
    data = bytearray(struct.pack("<I", len(texts)))
    for text, row in zip(texts, targets.T, strict=True):
        b = text.encode()
        data += struct.pack("<I", len(b))
        data += b
        data += struct.pack("<III", *row)
    return data, len(texts)


def smoke(i, exe):
    machine_preview.smoke(i, exe)
    for n in (0, 1, 128, 129, 2049, 4096, 4097, 4103, 4104, 32768, 131072):
        text = (b"raw \0?\n" * (n // 7 + 1))[:n]
        v = json.loads(
            subprocess.check_output(
                [exe, "--model", model(i), "--selective"], input=text
            )
        )
        assert v["quality"] == "estimate" and v["mode"] == "selective"
        assert v["family"] == PROFILES[i][0]
        assert v["method"] == "light-revised-machine-selective"
        assert v["total_bytes"] == n and v["sampled"] == (n > 4103)
        assert 0 <= v["tokens"] == v["text_tokens"] <= n
    for flags in (
        ["--fast"],
        ["--stream"],
        ["--selective"],
        ["--model", "no-such-model"],
    ):
        for args in (["--selective", *flags], [*flags, "--selective"]):
            result = subprocess.run(
                [exe, *args], input=b"?", check=False, capture_output=True
            )
            assert result.returncode == 2 and not result.stdout
    bad = subprocess.run(
        [exe, "--selective"], input=b"\xff", check=False, capture_output=True
    )
    assert bad.returncode == 2 and not bad.stdout
    if i == 0:
        flags = ["--model", model(i), "--image", "1024", "1024", "high"]
        media = json.loads(
            subprocess.check_output([exe, "--selective", *flags], input=b"Look.")
        )
        assert media["image_tokens"] > 0
        assert media["tokens"] == media["text_tokens"] + media["image_tokens"]


def verify(i, path, files, root, snapshot):
    # The ZIP names are compared against the fixed allow-list above.
    # Only explicitly selected paths are written under the temp directory.
    package = root / "package"
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == sorted("package/" + k for k in files)
        for k, expected in files.items():
            data = z.read("package/" + k)
            assert data == expected
            put(package / k, data)

    def cargo(action, *options):
        subprocess.run(
            ["cargo", action, "--quiet", "--offline", "--locked", *options],
            cwd=package,
            check=True,
        )

    cargo("test", "--workspace", "--release")
    cargo("build", "--release")
    if i == 0:
        cargo(
            "clippy",
            "--release",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        )
        cargo("check", "--target", "wasm32-unknown-unknown", "--lib")
    smoke(i, package / "target/release/light-preview")
    project = root / "client"
    put(project / "Cargo.toml", archive.CONSUMER.encode())
    put(project / "src/main.rs", CLIENT.read_bytes())
    put(project / "src/bin/example.rs", files["consumer.rs"])
    subprocess.run(
        ["cargo", "build", "--release", "--offline", "--quiet"], cwd=project, check=True
    )
    subprocess.run([project / "target/release/example"], cwd=project, check=True)
    exe = project / "target/release/check-preview"
    family = PROFILES[i][0]
    verified = {}
    for g in GROUPS:
        data, n = payload(i, g, snapshot)
        out = subprocess.check_output([exe, model(i)], cwd=project, input=data)
        assert out == f"{family} {n}\n".encode()
        verified[g] = n
    return verified


def one(i, snapshot, check):
    family = PROFILES[i][0]
    dst = DIR / f"tocolo-light-selective-{family}.zip"
    files = contents(i)
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as temp:
        root = Path(temp)
        path = dst if check else root / dst.name
        if not check:
            archive.write(path, files)
        verified = verify(i, path, files, root, snapshot)
        sha = digest(path)
        if not check:
            put(dst, path.read_bytes())
        catalog.write(
            dst.with_suffix(".zip.sha256"), f"{sha}  {dst.name}\n".encode(), check
        )
        assert digest(dst) == sha
    print(family, sha, sum(verified.values()), "verified", flush=True)
    return {
        "family": family,
        "example_model": model(i),
        "sha256": sha,
        "archive": dst.name,
        "bytes": dst.stat().st_size,
        "unpacked_bytes": sum(map(len, files.values())),
        "verified_texts": verified,
    }


def index(rows):
    text = (
        """# Tocolo Light with Selective

These private, offline Rust archives keep Fast and Balanced and add
an opt-in Selective experiment. Each includes its own parameters and
a Rust example. Use a separate extraction directory for each family.
Run the following from this directory on macOS.

```sh
shasum -a 256 -c tocolo-light-selective-o200k.zip.sha256
unzip -q tocolo-light-selective-o200k.zip -d o200k
cd o200k/package
cargo test --workspace --offline --locked --release
cargo build --offline --locked --release
```

"""
        + API
        + """
| Family | Example model | Download | Checksum |
| --- | --- | ---: | --- |
"""
    )
    for row in rows:
        f = row["archive"]
        text += f"| `{row['family']}` | `{row['example_model']}` | [{row['bytes'] / 2**20:.2f} MiB]({f}) | [SHA-256]({f}.sha256) |\n"
    return text.encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--family", choices=[PROFILES[i][0] for i in EXACT])
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    snapshot = policy.check_frozen()
    if args.family:
        one(
            next(i for i in EXACT if PROFILES[i][0] == args.family),
            snapshot,
            args.check,
        )
        return
    rows = [one(i, snapshot, args.check) for i in EXACT]
    assert snapshot == policy.check_frozen()
    report = {
        "reference": snapshot["reference"],
        "sources": {
            k: digest(ROOT / "lab" / k)
            for k in (
                "selective.rs",
                "selective_preview.py",
                "selective_consumer.rs",
                "multirate.rs",
            )
        },
        "predictions": {g: snapshot["inputs"][g] for g in GROUPS},
        "archives": rows,
    }
    export(REPORT, report, args.check)
    catalog.write(DIR / "SELECTIVE.md", index(rows), args.check)
    print(len(rows), "archives verified", flush=True)


if __name__ == "__main__":
    main()
