"""Build the browser ES module and pack it as dist/lexcount-wasm-VERSION.tgz."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from package_native import DIST, ROOT, VERSION, licenses

TARGET = "wasm32-unknown-unknown"
FEATURES = ["--no-default-features", "--features", "wasm"]


def main():
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--lib",
            "--target",
            TARGET,
            *FEATURES,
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
                *FEATURES,
            ],
            cwd=ROOT,
        )
    )
    wasm = Path(metadata["target_directory"]) / TARGET / "release/lexcount.wasm"
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run(
            ["wasm-bindgen", wasm, "--target", "web", "--out-dir", stage], check=True
        )
        (stage / "package.json").write_text(
            json.dumps(
                {
                    "name": "lexcount-wasm",
                    "version": VERSION,
                    "type": "module",
                    "main": "./lexcount.js",
                    "types": "./lexcount.d.ts",
                    "license": "MIT",
                    "files": ["*.js", "*.wasm", "*.d.ts", "THIRD_PARTY.txt", "LICENSE"],
                },
                indent=2,
            )
        )
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        (stage / "THIRD_PARTY.txt").write_bytes(licenses(metadata))
        tar = json.loads(
            subprocess.check_output(
                [shutil.which("npm"), "pack", "--json", "--pack-destination", DIST],
                cwd=stage,
            )
        )[0]["filename"]
        print(DIST / tar)


if __name__ == "__main__":
    main()
