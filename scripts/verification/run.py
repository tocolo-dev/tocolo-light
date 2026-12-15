"""Run local verification profiles and retain a revision-bound release report."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, read, require, sha, write
from packages import offline_prefix

LANES = (
    "prepare",
    "contracts",
    "inventory",
    "inventory-hf",
    "closed",
    "rust",
    "packages",
    "proof",
    "mutations",
    "performance",
)
PROFILES = {
    "release": LANES,
    "pr": ("contracts", "proof"),
    "nightly": ("contracts", "inventory", "inventory-hf", "closed"),
    "weekly": ("closed", "mutations", "performance", "drift"),
}
PROOF = "context_decision_agrees_with_widened_arithmetic"

# Reviewed download sources. The Qwen3-8B pin also covers the identical SHA for
# Qwen3 Reranker and Nemotron Labs Agent Context Aware.
PR_MODELS = (
    "BAAI/bge-large-en-v1.5",
    "gemini-2.5-pro",
    "google/gemma-4-E4B-it",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen3-VL-Embedding-2B",
    "Qwen/Qwen3.5-27B",
    "UCSC-VLAA/OpenEmbed-0.8B",
    "mistralai/Voxtral-4B-TTS-2603",
    "qwen-max",
    "skt/A.X-K2",
    "nlpai-lab/KURE-v3",
    "nlpai-lab/KURE-Reranker-base",
    "nlpai-lab/KURE-Reranker-nano",
    "dragonkue/bge-reranker-v2-m3-ko",
    "BAAI/bge-reranker-v2-m3",
    "cross-encoder/ms-marco-MiniLM-L12-v2",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "Alibaba-NLP/gte-multilingual-reranker-base",
    "Alibaba-NLP/gte-reranker-modernbert-base",
    "hindsight-ai/hs-rerank-1",
    # Both Voyage generations use the same bytes. Fetch the Apache-2.0 source.
    "rerank-3",
    "nvidia/Nemotron-3.5-Rerank-1B-BF16",
    "nvidia/llama-nemotron-rerank-1b-v2",
)


def kani_environment(out):
    return dict(
        os.environ,
        PATH=str(out / "tools/bin") + os.pathsep + os.environ["PATH"],
        KANI_HOME=str(out / "kani-home"),
        RUSTUP_HOME=str(out / "kani-rustup"),
        CARGO_TARGET_DIR=str(out / "kani-build"),
        # Reused proof targets can cache the absolute sysroot of a retired
        # worktree. Re-query rustc for proofs and mutants, retaining builds.
        CARGO_CACHE_RUSTC_INFO="0",
    )


def source_identity():
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    digest = hashlib.sha256()
    for name in sorted(n for n in paths if n):
        path = ROOT / name
        if path.is_file():
            digest.update(name.encode() + b"\0" + bytes.fromhex(sha(path)))
    return {
        "commit": head,
        "content_sha256": digest.hexdigest(),
        "dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)
        ),
    }


def findings(tree, path=""):
    if not isinstance(tree, dict):
        return
    children = []
    for name, value in tree.items():
        if isinstance(value, dict):
            children.extend(findings(value, path + "/" + name))
        elif isinstance(value, list):
            for i, row in enumerate(value):
                if isinstance(row, dict):
                    key = row.get("origins", [i])[0]
                    children.extend(findings(row, path + "/" + name + "/" + str(key)))
    status = tree.get("status")
    if status in ("failed", "unavailable", "review"):
        detail = tree.get("error", tree.get("scope", status))
        if not any(child["detail"] == detail for child in children):
            yield {"case": path, "status": status, "detail": detail}
    yield from children


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S.%fZ")
    history = out / "runs" / run_id
    history.mkdir(parents=True)
    env = dict(os.environ)
    # A developer's partial-cache filters must not narrow release evidence.
    env.pop("TOCOLO_TEST_MODELS", None)
    env.pop("TOCOLO_TEST_SCALAR_MODELS", None)
    # All Cargo commands run from ROOT. Resolve relative overrides once so the
    # package consumer and evidence hashes use the same output as the build.
    native_target = (ROOT / (env.get("CARGO_TARGET_DIR") or "target")).resolve()
    suffix = "dylib" if sys.platform == "darwin" else "so"
    native = "libtocolo." + suffix
    py = out / "oracle/bin/python"
    env.update(
        CARGO_TARGET_DIR=str(native_target),
        PYTHONPATH=str(ROOT / "bindings/python"),
        TOCOLO_TEST_CACHE=str(out / "assets"),
        TIKTOKEN_CACHE_DIR=str(out / "tiktoken-cache"),
        TOCOLO_LIBRARY=str(native_target / "release" / native),
    )
    lanes = list(dict.fromkeys(v for x in args.lanes for v in PROFILES.get(x, (x,))))
    snapshot = {
        "schema": 1,
        "run_id": run_id,
        "utc": now.isoformat(),
        "source": source_identity(),
        "platform": platform.platform(),
        "requested": lanes,
        "host_target": platform.machine(),
        "human_maintenance_minutes": args.maintenance_minutes,
        "lanes": {},
    }
    outputs = {}

    def command(name, cmd, *, cwd=ROOT, custom=None, offline=False):
        log = history / (name + ".log")
        with log.open("w") as f:
            result = subprocess.run(
                (offline_prefix(custom or env) if offline else [])
                + list(map(str, cmd)),
                cwd=cwd,
                env=custom or env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            tail = "\n".join(log.read_text(errors="replace").splitlines()[-8:])[-1200:]
            raise RuntimeError(f"{name} exited {result.returncode}: {tail}")
        return log

    def build_native(hf=False):
        features = "cli,ffi,parallel" + (",hf-tokenizers" if hf else "")
        target = out / "optional-hf" if hf else native_target
        command(
            "build-hf" if hf else "build-default",
            ["cargo", "build", "--locked", "--release", "--features", features],
            custom=dict(env, CARGO_TARGET_DIR=str(target)),
        )
        return target / "release" / native

    def worker(lane, *, offline=True, lib=None):
        # A successful exit is insufficient if a worker did not emit its output.
        result_file = out / (lane + ".json")
        result_file.unlink(missing_ok=True)
        command(
            lane,
            [py, ROOT / "scripts/verification/worker.py", lane, out],
            offline=offline,
            custom=dict(env, TOCOLO_LIBRARY=str(lib or env["TOCOLO_LIBRARY"])),
        )
        return read(result_file)

    def kani():
        config = kani_environment(out)
        launcher = out / "tools/bin/kani"
        if not launcher.exists():
            command(
                "install-kani",
                [
                    "cargo",
                    "install",
                    "--locked",
                    "--root",
                    out / "tools",
                    "--version",
                    "=0.68.0",
                    "kani-verifier",
                ],
            )
        if not (out / "kani-home/kani-0.68.0/toolchain/bin/cargo").is_file():
            command(
                "kani-profile", ["rustup", "set", "profile", "minimal"], custom=config
            )
            command("setup-kani", [launcher, "setup"], custom=config)
        version = command(
            "kani-version", ["cargo", "kani", "--version"], custom=config
        ).read_text()
        require("0.68.0" in version, version)
        return config

    def lane_result(lane):
        if lane in ("prepare", "prepare-pr"):
            command(
                "uv-venv",
                ["uv", "venv", "--allow-existing", "--python", "3.13", out / "oracle"],
            )
            command(
                "oracle-lock",
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    py,
                    "-r",
                    ROOT / "verification/requirements.txt",
                ],
            )
            if lane == "prepare-pr":
                for model in PR_MODELS:
                    command(
                        "pin-" + model.replace("/", "-"),
                        [
                            sys.executable,
                            ROOT / "scripts/fetch_tokenizer.py",
                            model,
                            "--cache",
                            out / "assets",
                        ],
                        custom={
                            k: v
                            for k, v in env.items()
                            if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
                        },
                    )
                return worker("fetch-pr", offline=False)
            # A missing artifact must not stop the independent reference downloads.
            manifest = history / "provision.json"
            try:
                command(
                    "fetch-pins",
                    [
                        sys.executable,
                        ROOT / "scripts/verification/provision.py",
                        out / "assets",
                        manifest,
                    ],
                )
            except RuntimeError as exc:
                if not manifest.exists():
                    raise
                provisioning = {"status": "failed", "error": str(exc)}
            else:
                provisioning = {"status": "passed"}
            references = worker("fetch-references", offline=False)
            return {
                "provisioning": provisioning,
                "pins": read(manifest),
                "references": references,
            }
        if lane in ("inventory", "inventory-hf", "contracts", "closed", "performance"):
            lib = build_native(lane == "inventory-hf")
            result = worker(lane, lib=lib)
            return {
                "library_sha256": sha(lib),
                "features": "cli,ffi,parallel"
                + (",hf-tokenizers" if lane == "inventory-hf" else ""),
                "results": result,
            }
        if lane == "browser":
            from browser_smoke import run as browser_smoke

            return browser_smoke()
        if lane == "drift":
            from drift import run as check_upstream

            return check_upstream(out / "references")
        if lane == "packages":
            command(
                "kotlin-compiler",
                [
                    sys.executable,
                    ROOT / "bindings/jvm/fetch_kotlin.py",
                    out / "references",
                ],
            )
            command(
                "jna-jar",
                [
                    sys.executable,
                    ROOT / "bindings/jvm/fetch_jna.py",
                    out / "references",
                ],
            )
            command(
                "release-identity",
                [sys.executable, ROOT / "scripts/verification/release_identity.py"],
            )
            command(
                "package-native", [sys.executable, ROOT / "scripts/package_native.py"]
            )
            command("package-wasm", [sys.executable, ROOT / "scripts/package_wasm.py"])
            command(
                "package-wasm-slim",
                [sys.executable, ROOT / "scripts/package_wasm.py", "--slim"],
            )
            return worker(
                lane, offline=False
            )  # Dependency installation precedes sandboxed consumer execution.
        if lane == "rust":
            commands = {
                "verification": [
                    sys.executable,
                    "-m",
                    "unittest",
                    "discover",
                    "-s",
                    "scripts/verification",
                ],
                "format": ["cargo", "fmt", "--check"],
                "clippy": [
                    "cargo",
                    "clippy",
                    "--locked",
                    "--all-targets",
                    "--features",
                    "cli,ffi,parallel",
                    "--",
                    "-D",
                    "warnings",
                ],
                "hf-clippy": [
                    "cargo",
                    "clippy",
                    "--locked",
                    "--all-targets",
                    "--features",
                    "cli,ffi,parallel,hf-tokenizers",
                    "--",
                    "-D",
                    "warnings",
                ],
                "minimal": [
                    "cargo",
                    "check",
                    "--locked",
                    "--no-default-features",
                    "--lib",
                ],
                "native-spm": [
                    "cargo",
                    "check",
                    "--locked",
                    "--no-default-features",
                    "--features",
                    "ffi,native-spm",
                    "--lib",
                ],
                "wasm": [
                    "cargo",
                    "check",
                    "--locked",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--no-default-features",
                    "--features",
                    "wasm",
                ],
                "wasm-slim": [
                    "cargo",
                    "check",
                    "--locked",
                    "--target",
                    "wasm32-unknown-unknown",
                    "--no-default-features",
                    "--features",
                    "wasm-slim",
                ],
                "default": ["cargo", "test", "--locked", "--release", "--lib"],
                "debug": [
                    "cargo",
                    "test",
                    "--locked",
                    "--features",
                    "cli,ffi,parallel",
                ],
                "release": [
                    "cargo",
                    "test",
                    "--locked",
                    "--release",
                    "--no-fail-fast",
                    "--features",
                    "cli,ffi,parallel",
                    "--",
                    "--include-ignored",
                ],
                "hf-release": [
                    "cargo",
                    "test",
                    "--locked",
                    "--release",
                    "--no-fail-fast",
                    "--features",
                    "cli,ffi,parallel,hf-tokenizers",
                    "--",
                    "--include-ignored",
                ],
                "crate": ["cargo", "package", "--locked", "--allow-dirty"],
            }

            def test_result(log):
                return {
                    "status": "passed",
                    "test_summaries": [
                        line
                        for line in log.read_text().splitlines()
                        if line.startswith(("test result:", "Ran ", "OK"))
                    ],
                }

            results = {}
            for name, cmd in commands.items():
                try:
                    log = command("rust-" + name, cmd)
                    results[name] = test_result(log)
                except RuntimeError as exc:
                    results[name] = {"status": "failed", "error": str(exc)}
            if results["crate"]["status"] == "passed":
                version = __import__("tomllib").loads(
                    (ROOT / "Cargo.toml").read_text()
                )["package"]["version"]
                crate = native_target / "package" / f"tocolo-{version}.crate"
                command(
                    "crate-docs",
                    [
                        sys.executable,
                        ROOT / "scripts/verification/check_crate_docs.py",
                        crate,
                    ],
                )
                log = command(
                    "crate-consumer",
                    [
                        "cargo",
                        "test",
                        "--locked",
                        "--manifest-path",
                        crate.with_suffix("") / "Cargo.toml",
                        "--features",
                        "cli,ffi,parallel",
                    ],
                )
                results["crate_consumer"] = {**test_result(log), "sha256": sha(crate)}
                log = command(
                    "fresh-consumer",
                    [
                        sys.executable,
                        ROOT / "scripts/verification/fresh_consumer.py",
                        crate.with_suffix(""),
                    ],
                )
                results["fresh_consumer"] = {
                    **test_result(log),
                    "resolution": [
                        line
                        for line in log.read_text().splitlines()
                        if line.startswith(
                            ("Consumer lock SHA-256 ", "unicode-", "unicode_")
                        )
                    ],
                }
            return results
        if lane == "proof":
            config = kani()
            log = command(
                "kani",
                ["cargo", "kani", "--harness", PROOF, "--output-format", "terse"],
                cwd=ROOT / "verification/kani",
                custom=config,
            )
            text = log.read_text()
            require(
                "1 successfully verified harnesses" in text,
                "Kani did not verify the named harness",
            )
            return {
                "harness": PROOF,
                "version": "0.68.0",
                "features": "default-features=false",
                "summary": text.split("VERIFICATION RESULT:")[-1].strip(),
            }
        if lane == "mutations":
            kani()
            return worker(lane, offline=False)
        if lane == "anneal":
            from anneal import run as pilot

            result = pilot(out, args.anneal_guest, args.ssh_config)
            toolchain = "leanprover/lean4:v4.35.0"
            lean_env = dict(env, ELAN_HOME=str(out / "elan"))
            command(
                "lean-install",
                ["elan", "toolchain", "install", toolchain],
                custom=lean_env,
            )
            command(
                "lean-spec",
                [
                    "elan",
                    "run",
                    toolchain,
                    "lean",
                    ROOT / "verification/anneal/Spec.lean",
                ],
                custom=lean_env,
                offline=True,
            )
            log = command(
                "cjk-enumeration",
                [
                    "cargo",
                    "test",
                    "--locked",
                    "--release",
                    "--lib",
                    "bert_cjk_policy_covers_every_unicode_scalar",
                ],
            )
            require("1 passed" in log.read_text(), "CJK test was filtered out")
            result.update(
                lean_spec_checked=toolchain, enumerated_unicode_scalars=1112064
            )
            return result
        raise ValueError(f"unknown lane {lane}")

    for lane in lanes:
        begin = time.monotonic()
        print(f"Running {lane}", flush=True)
        try:
            data = lane_result(lane)
            problems = list(findings(data, lane))
            state = "failed" if problems else "passed"
            if lane == "anneal" and data.get("status") == "unsupported":
                state = "unsupported"
        except Exception as exc:
            data = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            problems = list(findings(data, lane))
            state = "failed"
        outputs[lane] = data
        snapshot["lanes"][lane] = {
            "status": state,
            "seconds": round(time.monotonic() - begin, 3),
            "findings": problems,
        }
        print(f"{lane}: {state}", flush=True)
        write(history / "summary.json", snapshot)
    snapshot["source_at_end"] = source_identity()
    snapshot["stable_source"] = snapshot["source"] == snapshot["source_at_end"]
    snapshot["verdict"] = (
        "failed"
        if any(v["status"] == "failed" for v in snapshot["lanes"].values())
        or not snapshot["stable_source"]
        else "passed"
    )
    with gzip.open(history / "evidence.json.gz.tmp", "wt", encoding="utf-8") as file:
        json.dump({"run": snapshot, "evidence": outputs}, file, ensure_ascii=False)
    (history / "evidence.json.gz.tmp").replace(history / "evidence.json.gz")
    write(history / "summary.json", snapshot)
    print(f"{snapshot['verdict']}: {history / 'summary.json'}", flush=True)
    return int(snapshot["verdict"] != "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lanes",
        nargs="+",
        choices=[*PROFILES, *LANES, "prepare-pr", "drift", "browser", "anneal"],
    )
    parser.add_argument("--out", type=Path, default=ROOT / "target/verification")
    parser.add_argument("--anneal-guest", help="local x86-64 Linux VM SSH host alias")
    parser.add_argument("--ssh-config", type=Path)
    parser.add_argument(
        "--maintenance-minutes",
        type=float,
        help="actual human maintenance time for this run",
    )
    raise SystemExit(run(parser.parse_args()))
