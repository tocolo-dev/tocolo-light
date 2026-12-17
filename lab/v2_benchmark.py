"""Time public APIs on shared in-memory strings. Keep all raw data under target/."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess

from profiles import PROFILES, REF, ROOT
from tocolo_cost import read

DATA = ROOT / "target/lab"
LAB = DATA / "v2"
BENCH = LAB / "bench"
NATIVE = LAB / "native"
FRESH = ("instructions", "languages", "projects", "functions", "records")
INITIAL = ("alpaca", "mlqa", "code")
LEGACY = ("english", "external", "long", "test")
VALIDATION = INITIAL + LEGACY
SIZES = (8, 32, 128, 512, 1024, 2048, 4096, 8192, 32000, 128000)
MIXED_SIZES = (8192, 32000, 128000)
MIXED = tuple(
    f"{order}{k}" for k in MIXED_SIZES for order in ("grouped", "interleaved")
)
STRUCTURED = ("compact", "indented", "tools", "logs", "csv", "base64")
PROCESSES = 3
TRIALS = 11
ROUTES = (0, 1, 9, 15, 2)
TOKENX_SHA = "f7c7960bb3d050fc385dac05d7fd8c563e8f6cc7eafdf0f4a88e59eca4d57a64"


def path(name):
    return (DATA if name in LEGACY else LAB) / name


def prepare():
    BENCH.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "-p",
            "tocolo-light-lab",
            "--bin",
            "light-eval-v2",
        ],
        check=True,
        cwd=ROOT,
    )
    for name in FRESH + VALIDATION:
        d = path(name)
        with (d / "texts.jsonl").open() as f:
            texts = list(map(json.loads, f))
        if name in LEGACY and texts != read(name)[0]:
            raise ValueError("Validation texts changed")
        (BENCH / f"{name}.json").write_text(json.dumps(texts, ensure_ascii=False))
        with (d / "texts.bin").open("rb") as stream:
            for t in texts:
                b = t.encode()
                if (
                    stream.read(4) != struct.pack("<I", len(b))
                    or stream.read(len(b)) != b
                ):
                    raise ValueError(f"Text mismatch in {name}")
            if stream.read(1):
                raise ValueError(f"Unexpected trailing bytes in {name}")
            stream.seek(0)
            with (d / "v2-predictions.bin").open("wb") as out:
                subprocess.run(
                    [ROOT / "target/release/light-eval-v2"],
                    stdin=stream,
                    stdout=out,
                    check=True,
                )


def native(
    parallel,
    *,
    folder=NATIVE,
    light=ROOT,
    source="v2_bench.rs",
    reference=True,
    pool=False,
):
    folder.mkdir(parents=True, exist_ok=True)
    if parallel and not reference:
        raise ValueError("The parallel feature belongs to the reference tokenizer")
    dependency = (
        f"tocolo = {{ path = {json.dumps(str(REF))}, default-features = false, "
        'features = ["bundled-openai", "portable-spm", "fs", "simd"] }'
    )
    manifest = f"""[workspace]
[package]
name = "v2-benchmark"
version = "0.0.0"
edition = "2024"
publish = false

[dependencies]
tocolo-light = {{ path = {json.dumps(str(light))} }}
{dependency if reference else ""}
{'rayon = "=1.12.0"' if pool else ""}
serde_json = "1"

[features]
parallel = {json.dumps(["tocolo/parallel"] if reference else [])}

[profile.release]
lto = "thin"
strip = "symbols"

[[bin]]
name = "v2-benchmark"
path = {json.dumps(str(ROOT / "lab" / source))}
"""
    (folder / "Cargo.toml").write_text(manifest)
    # Start with the reference's pinned dependencies in this isolated workspace.
    shutil.copyfile(REF / "Cargo.lock", folder / "Cargo.lock")
    args = ["cargo", "build", "--offline", "--release", "--bin", "v2-benchmark"]
    if parallel:
        args.extend(["--features", "parallel"])
    subprocess.run(args, check=True, cwd=folder)
    return folder / "target/release/v2-benchmark"


def inputs(names):
    for name in names:
        size_test = name in MIXED + STRUCTURED or (
            name.startswith("t") and name[1:].isdigit()
        )
        folder = LAB / "sizes" if size_test else BENCH
        yield folder / (name + ".json")


def suites(kind):
    main = FRESH + INITIAL + LEGACY[:3]
    if kind == "parallel":
        yield 0, main + tuple("t" + str(n) for n in SIZES)
        for index in ROUTES[1:]:
            yield index, FRESH
    elif kind == "serial":
        yield 0, main + ("t512", "t8192", "t128000")
    elif kind == "mixed":
        yield 0, MIXED
    elif kind == "structured":
        yield 0, STRUCTURED
    else:
        yield 0, main + ("t128000",)


def measure(kind):
    if kind == "node":
        peer = DATA / "tokenx/tokenx.mjs"
        if hashlib.sha256(peer.read_bytes()).hexdigest() != TOKENX_SHA:
            raise ValueError("Stage TokenX 2.2.1 with lab/tokenx.py")
        command = ["node", ROOT / "lab/v2_tokenx.mjs", peer]
    else:
        command = [native(kind != "serial")]
    for iteration in range(PROCESSES):
        for profile, names in suites(kind):
            family, model, quality = PROFILES[profile]
            args = command + [str(TRIALS)]
            if kind != "node":
                args += [model, quality]
            # Rotate the input batches between processes.
            order = names[iteration:] + names[:iteration]
            print(kind, iteration, family, order, flush=True)
            with (BENCH / f"{kind}-{family}-{iteration}.jsonl").open("wb") as out:
                subprocess.run(
                    args + list(inputs(order)),
                    stdout=out,
                    cwd=ROOT,
                    check=True,
                    env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("prepare", "parallel", "serial", "node", "mixed", "structured"),
    )
    for task in cli.parse_args().tasks:
        if task == "prepare":
            prepare()
        else:
            measure(task)
