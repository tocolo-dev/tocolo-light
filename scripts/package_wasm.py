"""Build the browser ES module and pack it as dist/lexcount-wasm-VERSION.tgz."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_native import DIST, ROOT, VERSION, licenses

TARGET = "wasm32-unknown-unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--slim",
        action="store_true",
        help="Build without bundled OpenAI tables (wasm-slim feature for smallest browser bundle)",
    )
    args = ap.parse_args()
    feature = "wasm-slim" if args.slim else "wasm"
    features = ["--no-default-features", "--features", feature]
    subprocess.run(
        [
            "cargo",
            "build",
            "--profile",
            "wasm-release",
            "--locked",
            "--lib",
            "--target",
            TARGET,
            *features,
        ],
        cwd=ROOT,
        check=True,
    )
    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                TARGET,
                *features,
            ],
            cwd=ROOT,
        )
    )
    wasm = Path(metadata["target_directory"]) / TARGET / "wasm-release/lexcount.wasm"
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run(
            ["wasm-bindgen", wasm, "--target", "web", "--out-dir", stage], check=True
        )
        if wasm_opt := shutil.which("wasm-opt"):
            bg = stage / "lexcount_bg.wasm"
            if bg.is_file():
                bg_opt = stage / "lexcount_bg.opt.wasm"
                subprocess.run(
                    [
                        wasm_opt,
                        "-Oz",
                        "--enable-bulk-memory",
                        "--enable-nontrapping-float-to-int",
                        "--enable-sign-ext",
                        "--enable-mutable-globals",
                        "--enable-reference-types",
                        "--enable-multivalue",
                        str(bg),
                        "-o",
                        str(bg_opt),
                    ],
                    check=True,
                )
                os.replace(bg_opt, bg)
        else:
            print(
                "WARNING: wasm-opt not found in PATH; packaging unoptimized .wasm binary",
                file=sys.stderr,
            )
        (stage / "package.json").write_text(
            json.dumps(
                {
                    "name": "lexcount-wasm-slim" if args.slim else "lexcount-wasm",
                    "version": VERSION,
                    "description": (
                        "Offline WebAssembly token counting, budgeting, and cost estimation (slim bundle; bring your own tokenizer artifacts)"
                        if args.slim
                        else "Offline WebAssembly token counting, budgeting, profiling, and cost estimation"
                    ),
                    "keywords": ["tokenizer", "llm", "tokens", "bpe", "wasm", "ai"],
                    "type": "module",
                    "sideEffects": False,
                    "main": "./lexcount.js",
                    "types": "./lexcount.d.ts",
                    "exports": {
                        ".": {
                            "types": "./lexcount.d.ts",
                            "import": "./lexcount.js",
                            "default": "./lexcount.js",
                        },
                        "./lexcount_bg.wasm": "./lexcount_bg.wasm",
                    },
                    "license": "MIT",
                    "files": ["*.js", "*.wasm", "*.d.ts", "README.md", "THIRD_PARTY.txt", "LICENSE"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        shutil.copy(ROOT / "README.md", stage / "README.md")
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        (stage / "THIRD_PARTY.txt").write_bytes(licenses(metadata))
        npm = shutil.which("npm")
        if not npm:
            raise RuntimeError("npm is required to pack lexcount-wasm but was not found in PATH")
        tar = json.loads(
            subprocess.check_output(
                [npm, "pack", "--json", "--pack-destination", str(DIST)],
                cwd=stage,
            ).decode("utf-8")
        )[0]["filename"]
        print(DIST / tar)


if __name__ == "__main__":
    main()
