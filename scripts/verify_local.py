#!/usr/bin/env python3
"""All-in-one local pre-release verification matrix for running CI on a developer laptop."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from package import require_checks

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], *, cwd: Path = ROOT, extra_env: dict[str, str] | None = None) -> None:
    if cmd[0] == "cargo" and cmd[1] in ("check", "clippy", "doc", "test"):
        cmd = [*cmd[:2], "--locked", "--offline", *cmd[2:]]
    env = os.environ.copy()
    cargo_bin = str(Path.home() / ".cargo/bin")
    if cargo_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def optional_tools() -> tuple[dict[str, str], list[str]]:
    """Use the same TypeScript and .NET inputs as the individual package checks."""
    env = {}
    skipped = []
    ts = os.environ.get("TYPESCRIPT_TGZ")
    if ts:
        env["TYPESCRIPT_TGZ"] = str(Path(ts).resolve())
    else:
        for folder in (ROOT / "target/ci-tools", ROOT / "target"):
            path = folder / "typescript-5.9.3.tgz"
            if path.is_file():
                env["TYPESCRIPT_TGZ"] = str(path)
                break
        else:
            skipped.append("TypeScript")
    if not (os.environ.get("DOTNET") or shutil.which("dotnet")):
        skipped.append(".NET")
    return env, skipped


def main() -> None:
    require_checks()
    parser = argparse.ArgumentParser(description=__doc__)
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument(
        "--quick",
        action="store_true",
        help="Run Rust lints, docs, tests, and WASM checks only (skip full cross-ecosystem packaging)",
    )
    coverage.add_argument(
        "--require-all",
        action="store_true",
        help="Require TypeScript and .NET alongside all other local package checks",
    )
    args = parser.parse_args()
    pkg_env, skipped = optional_tools() if not args.quick else ({}, [])
    if args.require_all and skipped:
        parser.error("Missing " + ", ".join(skipped) + ". See docs/releasing.md for local tool settings.")
    started = time.monotonic()

    # 1. Hygiene, headers, markdown links, upstream catalog sync, core safety invariants
    lib_rs = (ROOT / "src/lib.rs").read_text(encoding="utf-8")
    assert "#![no_std]" in lib_rs and "#![forbid(unsafe_code)]" in lib_rs, (
        "src/lib.rs must retain #![no_std] and #![forbid(unsafe_code)]"
    )
    run(["cargo", "fmt", "--all", "--check"])
    run([sys.executable, "scripts/headers.py", "--check"])
    run([sys.executable, "scripts/check_links.py"])
    run([sys.executable, "scripts/release_assets.py"])
    run([sys.executable, "scripts/test_release.py"])
    if (ROOT / "target/reference/data/models.json").is_file() or os.environ.get("TOCOLO_REPO"):
        run([sys.executable, "scripts/sync_check.py", "--strict"])
    if (ROOT / "target/reference/data/artifacts.json").is_file():
        run([sys.executable, "lab/catalog.py", "--check"])

    # 2. Clippy, rustdoc, missing-docs
    run(["cargo", "clippy", "--workspace", "--all-targets", "--", "-D", "warnings"])
    run(["cargo", "clippy", "--no-default-features", "--all-targets", "--", "-D", "warnings"])
    run(
        [
            "cargo",
            "clippy",
            "--lib",
            "--bins",
            "--tests",
            "--no-default-features",
            "--features",
            "universal-only",
            "--",
            "-D",
            "warnings",
        ]
    )
    run(["cargo", "doc", "--no-deps", "--workspace"], extra_env={"RUSTDOCFLAGS": "-D warnings"})
    run(
        ["cargo", "doc", "--no-deps", "--no-default-features"],
        extra_env={"RUSTDOCFLAGS": "-D warnings"},
    )
    run(
        ["cargo", "doc", "--no-deps", "--no-default-features", "--features", "universal-only"],
        extra_env={"RUSTDOCFLAGS": "-D warnings"},
    )
    run(["cargo", "check", "--lib"], extra_env={"RUSTFLAGS": "-D missing-docs"})

    # 3. Rust tests + wasm32 no_std checks
    run(["cargo", "test", "--workspace"])
    run(["cargo", "test", "--no-default-features"])
    run(
        [
            "cargo",
            "test",
            "--lib",
            "--bins",
            "--tests",
            "--no-default-features",
            "--features",
            "universal-only",
        ]
    )
    run(["cargo", "test", "--examples"])
    # Check the native adapter in isolation and with a full-profile Rust
    # consumer in the same Cargo graph.
    run(["cargo", "test", "-p", "tocolo-light-native", "--lib", "--no-default-features", "--features", "universal-only"])
    run([
        "cargo", "test", "-p", "tocolo-light-native", "-p", "tocolo-light", "--lib",
        "--no-default-features", "--features", "tocolo-light-native/universal-only,tocolo-light/v3",
    ])
    run(["cargo", "test", "--workspace", "--release"])
    for extra_flags in ([], ["--no-default-features"], ["--no-default-features", "--features", "universal-only"]):
        run(["cargo", "check", "--target", "wasm32-unknown-unknown", "--lib", *extra_flags])

    if args.quick:
        print(f"\nQuick local verification PASSED in {time.monotonic() - started:.1f}s")
        return

    # 4. Crate packaging + external consumer
    run(["cargo", "package", "--locked", "--offline", "-p", "tocolo-light"])
    run([sys.executable, "scripts/test_crate.py"])
    run([sys.executable, "scripts/fixtures.py"])

    # 5. Native ZIP, Python wheels (portable + abi3), npm/WASM, TypeScript
    run([sys.executable, "scripts/package.py", "--abi3"])
    run([sys.executable, "scripts/test_packages.py", "--require-abi3"], extra_env=pkg_env)

    # 6–7. Cross-binding suite, Go vet and uncached race tests.
    lanes = ["c", "go", "ruby", "swift", "jvm", "browser"]
    if ".NET" not in skipped:
        lanes.append("dotnet")
    run(
        [sys.executable, "scripts/test_bindings.py", "--go-race", *lanes],
        extra_env={"GOEXPERIMENT": "cgocheck2"},
    )

    # 8. Ruby gem + JVM jar
    run([sys.executable, "scripts/package_extra.py", "--only", "ruby"])
    run([sys.executable, "scripts/package_extra.py", "--only", "jvm"])
    if "dotnet" in lanes:
        run([sys.executable, "scripts/package_extra.py", "--only", "dotnet"])

    # 9. Strict C11 / C++17 header compilation
    run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-Ibindings/include",
            "-fsyntax-only",
            "tests/native.c",
        ]
    )
    run(
        [
            "c++",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-Ibindings/include",
            "-Ibindings/cpp",
            "-fsyntax-only",
            "tests/native.cpp",
        ]
    )
    elapsed = time.monotonic() - started
    if skipped:
        print(f"\nLocal verification PASSED in {elapsed:.1f}s. Skipped {', '.join(skipped)}.")
    else:
        print(f"\nFull local verification PASSED in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
