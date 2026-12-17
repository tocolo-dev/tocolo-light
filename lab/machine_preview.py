"""Assemble the candidate calibration with numeric routing as a separate Rust crate."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numerals
import preview
from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest, put
from profiles import PROFILES, ROOT

PARAMETERS = ROOT / "lab/machine_parameters.json"
LABEL = "light-revised-machine-"


def destination(i):
    return preview.FOLDER / "candidate" / PROFILES[i][0]


def filenames(i):
    family = PROFILES[i][0]
    return {
        "corrected.bin": OUT / f"machine-corrected-{family}.bin",
        "extra.bin": OUT / f"machine-delta-{family}.bin",
    }


def verify(i):
    family = PROFILES[i][0]
    hashes = json.loads(PARAMETERS.read_bytes())[family]
    expected = {
        "corrected.bin": hashes["machine-corrected"],
        "extra.bin": hashes["machine-delta"],
    }
    for name, path in filenames(i).items():
        if digest(path) != expected[name]:
            raise ValueError(f"Unexpected calibration for {family} ({name})")
    return expected


def assemble(folder):
    # Finish the private overlay before copying into a Cargo project.
    # This preserves source timestamps on repeated builds.
    light = preview.core(folder, revised=True)
    preview.enable_splice(light)
    numerals.install(light)
    splice = light / "src/v2/boundary/stream/splice.rs"
    put(
        splice,
        splice.read_bytes().replace(b"light-composed-", b"light-composed-machine-"),
    )
    return light


def prepare(i):
    source = ROOT / "lab"
    dest = destination(i)
    expected = verify(i)
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as tmp:
        light = assemble(Path(tmp))
        for path in light.rglob("*"):
            if path.is_file():
                put(dest / "light" / path.relative_to(light), path.read_bytes())
    put(dest / "Cargo.toml", preview.MANIFEST.encode())
    for name in ("LICENSE", "NOTICE"):
        put(dest / name, (ROOT / name).read_bytes())
    put(dest / "src/family.txt", PROFILES[i][0].encode())
    for orig, name in (
        ("media", "media"),
        ("preview", "preview"),
        ("preview_lib", "lib"),
        ("preview_cli", "main"),
        ("revised", "revised"),
        ("splice_api", "splice"),
    ):
        raw = (source / f"{orig}.rs").read_bytes()
        if name == "lib":
            assert raw.count(b"mod preview;") == 1
            raw = raw.replace(b"mod preview;", b'#[path = "revised.rs"]\nmod preview;')
            raw = raw.replace(b"lab/preview.py", b"lab/machine_preview.py")
            raw += b"\npub mod splice;\n"
        if name == "revised":
            assert raw.count(b"light-revised-") == 3
            raw = raw.replace(b"light-revised-", LABEL.encode())
        put(dest / f"src/{name}.rs", raw)
    for name, path in filenames(i).items():
        copy = dest / f"src/{name}"
        put(copy, path.read_bytes())
        if digest(copy) != expected[name]:
            raise ValueError(f"Invalid {name}")
    return dest


def count(exe, raw, *args):
    response = subprocess.check_output([exe, *args], input=raw)
    if not response and not raw and "--stream" in args:
        return 0
    row = json.loads(response.splitlines()[-1])
    assert row["method"].startswith(LABEL)
    assert row["total_bytes"] == len(raw)
    return row["tokens"]


def smoke(i, exe):
    preview.smoke(i, exe, revised=True)
    for s in (b"0" * 71, b"9" * 67, b"5613097024" * 37, b"01" * 1024, b"\0\n192"):
        assert count(exe, s, "--fast") == count(exe, s, "--stream")
        count(exe, s)


def build(i, test=False):
    root = prepare(i)
    exe = root / "target/release/light-preview"

    def cargo(action, *options):
        subprocess.run(["cargo", action, "--offline", *options], cwd=root, check=True)

    cargo("build", "--release")
    if test:
        cargo("test", "--release", "--locked", "--workspace")
        cargo(
            "clippy",
            "--locked",
            "--release",
            "--workspace",
            "--all-targets",
            "--",
            "-D",
            "warnings",
        )
        cargo("check", "--locked", "--target", "wasm32-unknown-unknown", "--lib")
        smoke(i, exe)
    return exe


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    cli.add_argument("--test", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    slot = next(i for i in EXACT if PROFILES[i][0] == args.family)
    print(build(slot, args.test), flush=True)
