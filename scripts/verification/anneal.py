"""Time-boxed production eligibility experiment, run on x86-64 Linux or a local SSH guest."""

import argparse
import io
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from common import ROOT, expect, require, sha, write

REVISION = "463c29e117dba5b3771164a3e0d2640035c7384c"
TAG = "anneal-v0.2.0-alpha.17"


def run(out, guest=None, ssh_config=None):
    upstream = out / "anneal"
    if not upstream.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                TAG,
                "https://github.com/google/anneal.git",
                upstream,
            ],
            check=True,
        )
    revision = subprocess.check_output(
        ["git", "-C", upstream, "rev-parse", "HEAD"], text=True
    ).strip()
    expect(revision, REVISION)
    if not guest:
        require(
            platform.system() == "Linux" and platform.machine() == "x86_64",
            "supply a local x86-64 Linux guest or run natively on x86-64 Linux",
        )
    with tempfile.TemporaryDirectory(prefix="lexcount-anneal-") as temp:
        temp = Path(temp)
        # Compile the unmodified admission implementation from the tagged source in isolation.
        archive = subprocess.check_output(["git", "-C", upstream, "archive", REVISION])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(temp, filter="data")
        probe = temp / "trusted/cargo-anneal/src/bin/lexcount-admission.rs"
        probe.parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / "verification/anneal/admission.rs", probe)
        target = "x86_64-unknown-linux-musl" if guest else "x86_64-unknown-linux-gnu"
        env = dict(os.environ, CARGO_TARGET_DIR=str(out / "anneal-probe-build"))
        if guest:
            subprocess.run(["rustup", "target", "add", target], check=True)
            env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER"] = "rust-lld"
        subprocess.run(
            [
                "cargo",
                "build",
                "--locked",
                "--release",
                "--no-default-features",
                "-p",
                "cargo-anneal",
                "--bin",
                "lexcount-admission",
                "--target",
                target,
            ],
            cwd=temp,
            env=env,
            check=True,
        )
        files = {
            "admission": Path(env["CARGO_TARGET_DIR"])
            / target
            / "release/lexcount-admission",
            "probe.py": ROOT / "verification/anneal/probe.py",
            "Cargo.toml": ROOT / "Cargo.toml",
        }
        if guest:
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w") as tar:
                for name, path in files.items():
                    tar.add(path, arcname=name)
            cmd = [
                "ssh",
                *(["-F", str(ssh_config)] if ssh_config else []),
                guest,
                'set -eu; d=$(mktemp -d); trap \'rm -rf "$d"\' EXIT; cd "$d"; tar xf -; python3 probe.py',
            ]
            answer = json.loads(subprocess.check_output(cmd, input=data.getvalue()))
        else:
            stage = temp / "probe"
            stage.mkdir()
            for name, path in files.items():
                shutil.copy(path, stage / name)
            answer = json.loads(
                subprocess.check_output(["python3", "probe.py"], cwd=stage)
            )
        expect(answer["manifest_sha256"], sha(ROOT / "Cargo.toml"))
        expect(answer["probe_binary_sha256"], sha(files["admission"]))
        answer.update(
            upstream=REVISION,
            policy_source_sha256=sha(temp / "trusted/cargo-anneal/src/cargo_config.rs"),
            function="backends::wordpiece::is_chinese_char",
            source_sha256=sha(ROOT / "src/backends/wordpiece.rs"),
            lean_spec_sha256=sha(ROOT / "verification/anneal/Spec.lean"),
            receipt=None,
        )
        if answer["candidate"] == {"exit": 1, "diagnostic": "table [profile]"}:
            answer.update(
                status="unsupported",
                scope="Cargo shortcut manifest admission; MIR capture did not start",
            )
        else:
            answer.update(
                status="review",
                scope="eligibility changed; perform production capture and review a scoped proof",
            )
        return answer


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--guest")
    ap.add_argument("--ssh-config", type=Path)
    args = ap.parse_args()
    write(
        args.out / "anneal.json", run(args.out.resolve(), args.guest, args.ssh_config)
    )
