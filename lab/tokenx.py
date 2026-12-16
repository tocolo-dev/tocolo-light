"""Compare the released TokenX package to Light JS, with no dependency at runtime."""

import argparse
import json
import subprocess
import tarfile
import tomllib
from hashlib import sha256

from profiles import PROFILES, ROOT
from reference import oracle

TOOLS = ROOT / "target/tools"
LAB = ROOT / "target/lab"
OUT = LAB / "tokenx"
VERSION = "2.2.1"
FILES = {
    "tokenx-2.2.1.tgz": "700929f43afbe8e60e5a23e443685a0de2aec11249021589c60cf9cf29f89029",
    "tokenx-source-2.2.1.tgz": "88ad8ac0e06941920054e5a2b7d422fa1ecf56ac1703ec096b78d2d58e050ddd",
}


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        if sha256((TOOLS / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Incorrect SHA-256 for {name}")
    with tarfile.open(TOOLS / f"tokenx-{VERSION}.tgz") as ar:
        (OUT / "tokenx.mjs").write_bytes(
            ar.extractfile("package/dist/index.mjs").read()
        )
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    with tarfile.open(ROOT / f"dist/tocolo-light-{version}.tgz") as ar:
        (OUT / "light.mjs").write_bytes(ar.extractfile("package/node.js").read())
        (OUT / "core.wasm").write_bytes(ar.extractfile("package/core.wasm").read())

    # Match test/fixtures/samples.ts, including direct concatenation of the TS files.
    with tarfile.open(TOOLS / f"tokenx-source-{VERSION}.tgz") as ar:

        def read(name):
            return ar.extractfile(f"tokenx-{VERSION}/{name}").read().decode()

        samples = [
            "chat-transcript-en",
            "github-releases-api",
            "source",
            "vite-plugin-api-en",
            "cat-ja",
            "cat-ko",
            "cat-zh",
            "great-gatsby-en",
            "die-verwandlung-de",
        ]
        holdout = ["candide-fr", "whitehouse-cookbook-en", "library-ru"]
        docs = [
            read(f"test/fixtures/texts/{name}.txt")
            if name != "source"
            else "".join(
                read(f"src/{file}.ts") for file in ("index", "segments", "types")
            )
            for name in samples
        ]
        docs += [read(f"test/fixtures/holdout/{name}.txt") for name in holdout]
    payload = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in docs).encode()
    proc = subprocess.run(
        oracle(PROFILES[:1]), input=payload, check=True, capture_output=True
    )
    labels = list(map(int, proc.stdout.splitlines()))
    # Lock the tagged files. Their source row differs from the older bench chart.
    if labels[:9] != [293, 8075, 3560, 6901, 12437, 7117, 9057, 4391, 4437]:
        raise ValueError(f"Reference mismatch: {labels}")
    rows = [
        ["samples" if i < 9 else "holdout", name, text, label]
        for i, (name, text, label) in enumerate(
            zip(samples + holdout, docs, labels, strict=True)
        )
    ]
    (OUT / "data.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--sets", nargs="*", default=["test"])
    args = parser.parse_args()
    prepare()
    subprocess.run(
        [
            "node",
            ROOT / "lab/tokenx.mjs",
            OUT,
            "bench" if args.bench else "score",
            *args.sets,
        ],
        check=True,
    )
