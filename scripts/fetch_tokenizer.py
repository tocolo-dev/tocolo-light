"""Provision one pinned tokenizer. Counting never invokes this script."""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_PREFIX = "https://huggingface.co/"
CHUNK_SIZE = 65_536


def _resolve_artifact_repo(models_list, artifacts_map, model):
    if model in artifacts_map:
        return model
    low = model.lower()
    for repo in artifacts_map:
        if repo.lower() == low:
            return repo
    candidates = [model]
    for prefix in (
        "openrouter/",
        "openai/",
        "anthropic/",
        "google/",
        "bedrock/",
        "vertex/",
        "cloudflare/",
        "us.",
        "eu.",
        "apac.",
        "global.",
    ):
        if low.startswith(prefix):
            candidates.append(model[len(prefix):])
    for cand in candidates:
        for m in models_list:
            if m["id"] == cand:
                return m.get("artifact")
        cand_low = cand.lower()
        for m in models_list:
            if m["id"].lower() == cand_low:
                return m.get("artifact")
    return None


def _verify_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        lstat = os.lstat(path)
        if not stat.S_ISREG(lstat.st_mode) or lstat.st_size != expected_bytes:
            return False
        fd = os.open(path, flags)
    except OSError:
        return False
    digest = hashlib.sha256()
    total = 0
    try:
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size != expected_bytes:
                os.close(fd)
                return False
            handle = os.fdopen(fd, "rb")
        except OSError:
            os.close(fd)
            return False
        with handle:
            while True:
                chunk = handle.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_bytes:
                    return False
                digest.update(chunk)
    except OSError:
        return False
    return total == expected_bytes and digest.hexdigest() == expected_sha256


def _atomic_replace(temp: Path, dest: Path, expected_bytes: int, expected_sha256: str) -> None:
    try:
        os.replace(temp, dest)
    except PermissionError:
        if _verify_file(dest, expected_bytes, expected_sha256):
            temp.unlink(missing_ok=True)
            return
        raise


def install(model, cache, local=None):
    models_list = json.loads((ROOT / "data/models.json").read_text(encoding="utf-8"))
    artifacts_map = json.loads((ROOT / "data/artifacts.json").read_text(encoding="utf-8"))
    repo = _resolve_artifact_repo(models_list, artifacts_map, model)
    if not repo:
        raise ValueError(f"No pinned external tokenizer for {model}")
    pin = artifacts_map[repo]
    url = pin.get("url")
    if not url:
        revision = pin.get("revision")
        if revision:
            url = f"{HF_PREFIX}{repo}/resolve/{revision}/tokenizer.json"
    rev_label = pin.get("revision") or "pinned"
    print(f"{repo}@{rev_label} ({pin['license']})\n{url or '(local artifact only)'}")
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / pin["sha256"]
    if _verify_file(dest, pin["bytes"], pin["sha256"]):
        return dest
    with tempfile.TemporaryDirectory(dir=cache, prefix=".lexcount-tmp-") as stage_dir:
        temp = Path(stage_dir) / "download"
        if local is None:
            if not url:
                raise ValueError(
                    f"{repo} has no public download URL; pass --file to install from a local file"
                )
            if not url.startswith("https://"):
                raise ValueError(f"Refusing non-HTTPS artifact URL for {repo}")
            cmd = [
                "curl",
                "--disable",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--max-redirs",
                "5",
                "--fail",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                "--max-filesize",
                str(pin["bytes"]),
                "--silent",
                "--show-error",
                "-o",
                str(temp),
            ]
            curl_input = None
            token = os.environ.get("HF_TOKEN", "")
            if token and url.startswith(HF_PREFIX):
                if len(token.encode("utf-8")) > 8192:
                    raise ValueError("HF_TOKEN exceeds 8192-byte limit")
                if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
                    raise ValueError("HF_TOKEN must not contain control characters")
                escaped = token.replace("\\", "\\\\").replace('"', '\\"')
                cmd.extend(["--config", "-"])
                curl_input = f'header = "Authorization: Bearer {escaped}"\n'.encode("utf-8")
            cmd.extend(["--", url])
            subprocess.run(cmd, input=curl_input, check=True)
        else:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
            src_fd = os.open(local, flags)
            try:
                st = os.fstat(src_fd)
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"Artifact source is not a regular file: {local}")
                if st.st_size != pin["bytes"]:
                    raise ValueError(
                        f"Length mismatch for {model}: expected {pin['bytes']} bytes, got {st.st_size}"
                    )
                digest = hashlib.sha256()
                total = 0
                with os.fdopen(src_fd, "rb") as src_f, open(temp, "wb") as dst_f:
                    src_fd = -1
                    while True:
                        chunk = src_f.read(min(CHUNK_SIZE, pin["bytes"] - total + 1))
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > pin["bytes"]:
                            raise ValueError(f"Source file grew beyond pinned {pin['bytes']} bytes")
                        digest.update(chunk)
                        dst_f.write(chunk)
                if total != pin["bytes"] or digest.hexdigest() != pin["sha256"]:
                    raise ValueError(f"Tokenizer does not match the pinned bytes for {model}")
            finally:
                if src_fd >= 0:
                    os.close(src_fd)
        if not _verify_file(temp, pin["bytes"], pin["sha256"]):
            raise ValueError(f"Tokenizer does not match the pinned bytes for {model}")
        _atomic_replace(temp, dest, pin["bytes"], pin["sha256"])
        return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ["LEXCOUNT_CACHE"]) if os.environ.get("LEXCOUNT_CACHE") else None,
        help="Tokenizer cache directory (defaults to LEXCOUNT_CACHE if set)",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Install a local tokenizer file (tokenizer.json, .tiktoken, tekken.json, .model, etc.), including from an authorized gated download",
    )
    args = parser.parse_args()
    if args.cache is None:
        parser.error("--cache DIRECTORY or LEXCOUNT_CACHE is required")
    try:
        print(install(args.model, args.cache, args.file))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"{e}\n")
