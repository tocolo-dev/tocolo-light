"""Build an unpublished, offline Rust preview with one embedded text family."""

import argparse
import json
import subprocess

from boundary_count import EXACT
from boundary_labels import OUT
from energy import DATA, digest, private_crate, put
from panel_references import model
from profiles import PROFILES, ROOT

FOLDER = DATA / "preview"
PARAMETERS = ROOT / "lab/preview_parameters.json"
MANIFEST = """[workspace]
[package]
name = "tocolo-light-preview"
version = "0.0.0"
edition = "2024"
rust-version = "1.91"
publish = false

[dependencies]
tocolo-light = { path = "light" }

[[bin]]
name = "light-preview"
path = "src/main.rs"

[profile.release]
strip = "symbols"
lto = "thin"
"""


def core(folder):
    # These additions are only visible inside this ignored assembly.
    return private_crate(
        folder,
        boundary=True,
        modules=("six",),
        extensions=(("boundary", "stream"),),
        exposed=(("boundary", "stream"),),
    )


def filenames(i):
    family = PROFILES[i][0]
    return {
        "corrected.bin": OUT / f"command-corrected-{family}.bin",
        "extra.bin": OUT / f"six-delta-{family}.bin",
    }


def verify(i):
    family = PROFILES[i][0]
    keys = json.loads(PARAMETERS.read_bytes())[family]
    for name, path in filenames(i).items():
        if digest(path) != keys[name]:
            raise ValueError(f"Unexpected calibration for {family} ({name})")
    return keys


def destination(i):
    return FOLDER / PROFILES[i][0]


def prepare(i):
    source = ROOT / "lab"
    dest = destination(i)
    expected = verify(i)
    core(dest)
    put(dest / "Cargo.toml", MANIFEST.encode())
    for name in ("LICENSE", "NOTICE"):
        put(dest / name, (ROOT / name).read_bytes())
    put(dest / "src/family.txt", PROFILES[i][0].encode())
    for name, new in [
        ("media", "media"),
        ("preview", "preview"),
        ("preview_lib", "lib"),
        ("preview_cli", "main"),
    ]:
        put(dest / f"src/{new}.rs", (source / f"{name}.rs").read_bytes())
    for name, path in filenames(i).items():
        copy = dest / f"src/{name}"
        put(copy, path.read_bytes())
        if digest(copy) != expected[name]:
            raise ValueError(f"Invalid {name}")
    return dest


def smoke(i, exe):
    def run(text, *args, invalid=False):
        p = subprocess.run([exe, *args], input=text, capture_output=True, check=False)
        if invalid:
            assert p.returncode == 2 and not p.stdout
            return None
        assert p.returncode == 0, p.stderr
        rows = [json.loads(line) for line in p.stdout.splitlines()]
        for r in rows:
            assert r["family"] == PROFILES[i][0] and r["quality"] == "estimate"
            assert r["tokens"] == sum(
                r[k + "_tokens"] for k in ("text", "image", "audio", "video")
            )
            assert r["sampled"] == (r["sampled_bytes"] < r["total_bytes"])
        return rows

    args = ("--model", model(i))
    assert run(b"", *args)[0]["tokens"] == 0
    content = "hi\n🌊abc\r\n\0 a".encode()
    raw = run(content, *args)[0]
    assert raw["mode"] == "balanced" and raw["total_bytes"] == len(content)
    assert run(content)[0] == raw
    flow = run(content, "--stream", *args)
    assert len(flow) == 3
    assert flow[-1]["tokens"] == run(content, "--fast", *args)[0]["tokens"]
    assert flow[-1]["total_bytes"] == len(content)
    assert run(b"a." * 17500, "--fast")[0]["sampled_bytes"] == 2048
    assert run(b"a." * 17500)[0]["sampled_bytes"] == 8192
    run(b"x", "--model", "not-a-model", invalid=True)
    run(b"x", "--model", model(1 if i == 0 else 0), invalid=True)
    run(bytes([255]), invalid=True)
    run(b"x", "--stream", "--fast", invalid=True)
    run(b"x", "--image", "1", "4", "auto", invalid=True)
    run(b"x", *args, "--image", "0", "800", "high", invalid=True)
    if i == 0:
        part = ("--image", "1024", "1024", "high")
        mixed = run(content, *args, *part)[0]
        assert mixed["text_tokens"] == raw["text_tokens"]
        assert mixed["image_tokens"] > 0
        more = run(content, *args, *part, *part, "--stream")
        assert all(r["image_tokens"] == mixed["image_tokens"] * 2 for r in more)
    print("Verified preview", model(i), exe.stat().st_size, flush=True)


def build(i, test=False):
    root = prepare(i)
    exe = root / "target/release/light-preview"

    def cargo(action, *options):
        subprocess.run(["cargo", action, "--offline", *options], cwd=root, check=True)

    cargo("build", "--release")
    if test:
        cargo("test", "--locked", "--release", "--workspace")
        cargo(
            "clippy",
            "--locked",
            "--release",
            "--all-targets",
            "--workspace",
            "--",
            "-D",
            "warnings",
        )
        cargo("check", "--locked", "--target", "wasm32-unknown-unknown", "--lib")
        smoke(i, exe)
    print(exe, flush=True)
    return exe


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    cli.add_argument("--test", action="store_true")
    options = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    slot = next(i for i in EXACT if PROFILES[i][0] == options.family)
    build(slot, options.test)
