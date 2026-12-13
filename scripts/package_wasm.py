"""Build the browser ES module and pack it as dist/tocolo-wasm-VERSION.tgz."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_native import (
    DIST,
    ROOT,
    VERSION,
    check_build_paths,
    licenses,
    pack_npm,
    package_cargo,
)

TARGET = "wasm32-unknown-unknown"


def package_manifest(package, *, slim=False, repository=None, homepage=None):
    files = ["tocolo.js", "tocolo_bg.wasm", "tocolo.d.ts", "tocolo_bg.wasm.d.ts"]
    manifest = {
        "name": package,
        "version": VERSION,
        "description": (
            "Offline WebAssembly token counting, budgeting, and cost estimation (slim bundle; bring your own tokenizer artifacts)"
            if slim
            else "Offline WebAssembly token counting, budgeting, profiling, and cost estimation"
        ),
        "keywords": ["tokenizer", "llm", "tokens", "bpe", "wasm", "ai"],
        "type": "module",
        "sideEffects": False,
        "main": "./tocolo.js",
        "types": "./tocolo.d.ts",
        "exports": {
            ".": {
                "types": "./tocolo.d.ts",
                "import": "./tocolo.js",
                "default": "./tocolo.js",
            },
            "./tocolo_bg.wasm": "./tocolo_bg.wasm",
        },
        "license": "MIT",
        "files": [*files, "README.md", "THIRD_PARTY.txt", "LICENSE"],
    }
    if repository:
        manifest["repository"] = {"type": "git", "url": repository}
    if homepage:
        manifest["homepage"] = homepage
    return manifest, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--slim",
        action="store_true",
        help="Build without bundled OpenAI tables (wasm-slim feature for smallest browser bundle)",
    )
    ap.add_argument(
        "--site",
        action="store_true",
        help="Write the slim module and notices to site/pkg instead of packing an npm archive",
    )
    ap.add_argument(
        "--repository",
        help="Fallback Git repository URL for package.json when Cargo.toml does not set package.repository",
    )
    args = ap.parse_args()
    feature = "wasm-slim" if args.slim or args.site else "wasm"
    features = ["--no-default-features", "--features", feature]
    env = os.environ.copy()
    subprocess.run(
        [
            *package_cargo(env),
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
        env=env,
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
    wasm = Path(metadata["target_directory"]) / TARGET / "wasm-release/tocolo.wasm"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run(
            ["wasm-bindgen", wasm, "--target", "web", "--out-dir", stage], check=True
        )
        if wasm_opt := shutil.which("wasm-opt"):
            bg = stage / "tocolo_bg.wasm"
            if bg.is_file():
                bg_opt = stage / "tocolo_bg.opt.wasm"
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
        elif args.site:
            raise RuntimeError("wasm-opt is required for the Pages build")
        else:
            print(
                "WARNING: wasm-opt not found in PATH; packaging unoptimized .wasm binary",
                file=sys.stderr,
            )
        check_build_paths(stage / "tocolo_bg.wasm", env)
        (stage / "THIRD_PARTY.txt").write_bytes(licenses(metadata))
        if args.site:
            out = ROOT / "site/pkg"
            out.mkdir(exist_ok=True)
            for name in ("tocolo.js", "tocolo_bg.wasm", "THIRD_PARTY.txt"):
                shutil.copyfile(stage / name, out / name)
            for table in ("cl100k_base.bin.zst", "o200k_base.bin.zst"):
                shutil.copyfile(ROOT / "src/backends/bpe_data" / table, out / table)
            return
        DIST.mkdir(exist_ok=True)
        cargo_pkg = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))[
            "package"
        ]
        package = "tocolo-wasm-slim" if args.slim else "tocolo-wasm"
        manifest, files = package_manifest(
            package,
            slim=args.slim,
            repository=cargo_pkg.get("repository") or args.repository,
            homepage=cargo_pkg.get("homepage"),
        )
        (stage / "package.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        readme = "slim/README.md" if args.slim else "README.md"
        shutil.copy(ROOT / "bindings/wasm" / readme, stage / "README.md")
        shutil.copy(ROOT / "LICENSE", stage / "LICENSE")
        pack_npm(stage, files, f"{package}-{VERSION}.tgz")


if __name__ == "__main__":
    main()
