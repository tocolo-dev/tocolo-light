"""Create a private, relocatable source archive from one verified local preview."""

import argparse
import hashlib
import subprocess
import tempfile
import zipfile
from pathlib import Path

import machine_preview
import preview
from boundary_count import EXACT
from energy import digest
from profiles import PROFILES, ROOT

# Copy only the known runtime files. Never traverse target recursively or
# include previous experiment outputs, CLI inputs, or intermediate tables.
INCLUDE = (
    "Cargo.toml",
    "Cargo.lock",
    "LICENSE",
    "NOTICE",
    "src/main.rs",
    "src/lib.rs",
    "src/family.txt",
    "src/media.rs",
    "src/preview.rs",
    "src/corrected.bin",
    "src/extra.bin",
    "light/build.rs",
    "light/src/catalog.rs",
    "light/src/corrections.bin",
    "light/src/density.bin",
    "light/src/density.rs",
    "light/src/groups.rs",
    "light/src/lib.rs",
    "light/src/pairs.rs",
    "light/src/sample.rs",
    "light/src/scan.rs",
    "light/src/tiers.bin",
    "light/src/weights.rs",
    "light/src/v2/context.bin",
    "light/src/v2/fast.bin",
    "light/src/v2/mod.rs",
    "light/src/v2/runs.rs",
    "light/src/v2/runs.bin",
    "light/src/v2/experiments.rs",
    "light/src/v2/six.rs",
    "light/src/v2/boundary.rs",
    "light/src/v2/boundary/stream.rs",
)
CONSUMER = """[workspace]
[package]
name = "check-preview"
edition = "2024"
publish = false
[dependencies]
tocolo-light-preview = { path = "../package" }
"""
CLIENT = """use tocolo_light_preview::{Estimator, Mode, FAMILY};
fn main() {
    let c = Estimator::new(FAMILY).unwrap();
    let s = "Hello, 世界! 🌱";
    let e = c.estimate(s, Mode::Balanced);
    assert_eq!(e.tokens, c.tokens(s, Mode::Balanced));
    assert_eq!(e.quality, "estimate");
    let mut stream = c.session();
    stream.push("Hello, ").unwrap();
    assert_eq!(stream.push("世界! 🌱").unwrap(), c.tokens(s, Mode::Fast));
}
"""


def contents(i, *, revised=False, candidate=False):
    if candidate:
        work = machine_preview.destination(i)
        expected = machine_preview.verify(i)
        revised = True
    else:
        work = preview.destination(i, revised=revised)
        expected = preview.verify(i, revised=revised)
    extra = (
        (
            "src/revised.rs",
            "src/splice.rs",
            "light/src/v2/fold.rs",
            "light/src/v2/boundary/stream/splice.rs",
        )
        if revised
        else ()
    )
    if candidate:
        extra += ("light/src/v2/numbers.rs",)
    files = {name: (work / name).read_bytes() for name in INCLUDE + extra}
    # This local crate is an implementation detail of the prototype.
    manifest = (work / "light/Cargo.toml").read_text().split("readme =")[0]
    assert 'name = "tocolo-light"' in manifest
    files["light/Cargo.toml"] = (manifest + "publish = false\n").encode()
    family = PROFILES[i][0]
    edition = (
        "candidate"
        if candidate
        else "revised preview"
        if revised
        else "original preview"
    )
    main = "revised" if revised else "preview"
    files["README.md"] = f"""# Tocolo Light internal {edition} for {family}

Local experiment. Keep the archive private. Do not publish it.

With Rust 1.91 or newer, run from this directory

```sh
cargo test --workspace --offline --locked --release
cargo build --offline --locked --release
printf 'Hello, world!' | target/release/light-preview
printf 'one\\ntwo\\n' | target/release/light-preview --stream
target/release/light-preview --help
```

The library is `tocolo_light_preview`. Select `Estimator::new(FAMILY)`
or use a supported model ID from this family. Other families are rejected.
The example in `consumer.rs` imports the library from Rust. Use this
directory as a path dependency. See `src/{main}.rs` and `src/media.rs`
for the API and `CALIBRATION.md` for data sources and experiment details.
The underlying source came from the separate Tocolo Light lab. The lab
commands and their relative links assume the full lab checkout.

These estimates cover raw text and explicitly supplied media metadata.
They exclude chat framing and billing. Use the exact tokenizer for a
hard limit. The two counting modes share integer calibration tables.
The live count processes every byte, so long messages can differ from a
single sampled count. Never sum independently rounded chunk estimates.
""".encode()
    client = CLIENT
    if revised:
        files["README.md"] += b"""
The revised edition includes reusable summaries. Use one composer for
all the pieces you intend to join. Summaries include raw boundary bytes
and should stay as private as the text. Preparing a summary processes
the entire fragment even on long inputs. See consumer.rs for an example.
"""
        end = client.rindex("}")
        client = (
            client[:end]
            + """    let model = c.balanced_composer();
    let greeting = model.prepare("Hello, ");
    let name = model.prepare("世界");
    let end = model.prepare("! 🌱");
    assert_eq!(greeting.with_insert("世界", &end).unwrap(), e.tokens);
    let joined = greeting.join(&name).unwrap().join(&end).unwrap();
    assert_eq!(joined.tokens(), e.tokens);
    assert!(!joined.estimate().sampled());
}
"""
        )
    if candidate:
        files["README.md"] += b"""
This candidate includes extra calibration on synthetic structured text.
GLM-4 and GLM-5 use the repeated-digit shortcut only for repeated copies
of the same digit in the inspected bytes. The two original preview
editions remain available in the lab for comparison.
"""
    files["consumer.rs"] = client.encode()
    files["CALIBRATION.md"] = (ROOT / "lab/README.md").read_bytes()
    for name, sha in expected.items():
        assert hashlib.sha256(files["src/" + name]).hexdigest() == sha
    return files


def write(path, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for name, data in sorted(files.items()):
            item = zipfile.ZipInfo("package/" + name)
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def test(i, path, files, *, revised=False, candidate=False):
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as folder:
        temp = Path(folder)
        with zipfile.ZipFile(path) as z:
            assert sorted(z.namelist()) == sorted("package/" + p for p in files)
            for name, data in files.items():
                raw = z.read("package/" + name)
                assert raw == data
                dst = temp / "package" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(raw)
        package = temp / "package"
        for action in ("test", "build"):
            subprocess.run(
                ["cargo", action, "--workspace", "--offline", "--locked", "--release"],
                cwd=package,
                check=True,
            )
        exe = package / "target/release/light-preview"
        if candidate:
            machine_preview.smoke(i, exe)
        else:
            preview.smoke(i, exe, revised=revised)
        project = temp / "consumer"
        (project / "src").mkdir(parents=True)
        (project / "Cargo.toml").write_text(CONSUMER)
        (project / "src/main.rs").write_bytes(files["consumer.rs"])
        subprocess.run(
            ["cargo", "run", "--offline", "--release"], cwd=project, check=True
        )


def archive(i, *, revised=False, candidate=False):
    if candidate:
        machine_preview.build(i)
    else:
        preview.build(i, revised=revised)
    files = contents(i, revised=revised, candidate=candidate)
    family = PROFILES[i][0]
    name = "candidate" if candidate else "revised" if revised else "preview"
    path = ROOT / "dist" / "research" / f"tocolo-light-{name}-{family}.zip"
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as folder:
        staging = Path(folder) / path.name
        write(staging, files)
        test(i, staging, files, revised=revised, candidate=candidate)
        path.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(path)
    checksum = digest(path)
    path.with_suffix(".zip.sha256").write_text(f"{checksum}  {path.name}\n")
    print(path, path.stat().st_size, checksum)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    editions = cli.add_mutually_exclusive_group()
    editions.add_argument("--revised", action="store_true")
    editions.add_argument("--candidate", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    archive(
        next(i for i in EXACT if PROFILES[i][0] == args.family),
        revised=args.revised,
        candidate=args.candidate,
    )
