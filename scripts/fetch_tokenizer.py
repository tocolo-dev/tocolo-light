"""Provision one pinned tokenizer from a source checkout, without a compiled library."""

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
# The cache I/O helpers are pure Python. Only model lookup requires the native
# library, so use the source registry here and retain curl's system TLS roots.
from tocolo.cache import (
    _artifact_download_url,
    _atomic_replace,
    _check_destination,
    _stream_into_temp,
    _verify_file,
)


def _resolve_artifact_repo(models_list, artifacts_map, model):
    if model in artifacts_map:
        return model
    low = model.lower()
    for repo in artifacts_map:
        if repo.lower() == low:
            return repo
    # Gateway names can refer to different checkpoints than the native ID.
    if low.startswith("openrouter/"):
        route = low.removeprefix("openrouter/")
        aliases = json.loads((ROOT / "data/openrouter_aliases.json").read_bytes())
        for group in aliases.values():
            if route in group:
                target = group[route]
                for entry in models_list:
                    if entry["id"] == target:
                        return entry.get("artifact")
                raise ValueError(f"unregistered OpenRouter target {target}")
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
            candidates.append(model[len(prefix) :])
    for cand in candidates:
        for m in models_list:
            if m["id"] == cand:
                return m.get("artifact")
        cand_low = cand.lower()
        for m in models_list:
            if m["id"].lower() == cand_low:
                return m.get("artifact")
    return None


def validated_digest(repo, pin):
    digest = pin.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"invalid artifact SHA-256 for {repo}")
    if type(pin.get("bytes")) is not int or pin["bytes"] <= 0:
        raise ValueError(f"invalid artifact length for {repo}")
    return digest


def _curl(url, size):
    if not url.startswith("https://"):
        raise ValueError("refusing non-HTTPS artifact URL")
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
        str(size),
        "--silent",
        "--show-error",
    ]
    env = os.environ.copy()
    token = env.pop("HF_TOKEN", "")
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    config = None
    if token and url.startswith("https://huggingface.co/"):
        if len(token.encode("utf-8")) > 8192:
            raise ValueError("HF_TOKEN exceeds 8192-byte limit")
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
            raise ValueError("HF_TOKEN must not contain control characters")
        escaped = token.replace("\\", "\\\\").replace('"', '\\"')
        cmd.extend(["--config", "-"])
        config = f'header = "Authorization: Bearer {escaped}"\n'.encode("utf-8")
    cmd.extend(["--", url])
    return cmd, config, env


def _install_pin(repo, pin, cache, *, local=None):
    digest = validated_digest(repo, pin)
    size = pin["bytes"]
    url = _artifact_download_url(repo, pin)
    rev_label = pin.get("revision") or "pinned"
    print(f"{repo}@{rev_label} ({pin['license']})\n{url or '(local artifact only)'}")
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / digest
    if _verify_file(dest, size, digest):
        return dest
    _check_destination(dest)
    temp = None
    try:
        if local is not None:

            def nonblocking(path, flags):
                return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))

            with open(local, "rb", opener=nonblocking) as src:
                st = os.fstat(src.fileno())
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"artifact source is not a regular file: {local}")
                if st.st_size != size:
                    raise ValueError(
                        f"length mismatch for {repo}: expected {size} bytes, got {st.st_size}"
                    )
                temp = _stream_into_temp(src, cache, size, digest, repo)
        else:
            if not url:
                raise ValueError(f"{repo} has no public download URL; pass --file")
            cmd, config, env = _curl(url, size)
            # Bound every response while reading, even with an older curl
            # or an unknown Content-Length. Only our staging code writes bytes.
            with subprocess.Popen(
                cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as proc:
                try:
                    with proc.stdin:
                        if config is not None:
                            proc.stdin.write(config)
                    temp = _stream_into_temp(proc.stdout, cache, size, digest, repo)
                    status = proc.wait()
                except BaseException:
                    proc.kill()
                    raise
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
        _atomic_replace(temp, dest, size, digest)
    except BaseException:
        if temp is not None:
            Path(temp).unlink(missing_ok=True)
        raise
    return dest


def install(model, cache, local=None):
    models = json.loads((ROOT / "data/models.json").read_bytes())
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    repo = _resolve_artifact_repo(models, pins, model)
    if not repo:
        raise ValueError(f"No pinned external tokenizer for {model}")
    return _install_pin(repo, pins[repo], cache, local=local)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ["TOCOLO_CACHE"])
        if os.environ.get("TOCOLO_CACHE")
        else None,
        help="Tokenizer cache directory (defaults to TOCOLO_CACHE if set)",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Install a local tokenizer file (tokenizer.json, .tiktoken, tekken.json, .model, etc.), including from an authorized gated download",
    )
    args = parser.parse_args()
    if args.cache is None:
        parser.error("--cache DIRECTORY or TOCOLO_CACHE is required")
    try:
        print(install(args.model, args.cache, args.file))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"{e}\n")
