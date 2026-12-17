"""Verify an isolated native experiment and its no_std Rust core."""

import subprocess


def test_native(folder):
    for cmd in (
        ("test", "--release", "-p", "tocolo-light", "--lib"),
        (
            "clippy",
            "--release",
            "--features",
            "parallel",
            "--bin",
            "v2-benchmark",
            "--",
            "-D",
            "warnings",
        ),
        (
            "clippy",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--tests",
            "--",
            "-D",
            "warnings",
        ),
        (
            "check",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--target",
            "wasm32-unknown-unknown",
        ),
    ):
        subprocess.run(
            ["cargo", cmd[0], "--offline", "--locked", *cmd[1:]], cwd=folder, check=True
        )
