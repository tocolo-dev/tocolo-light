"""Provision one pinned tokenizer. Counting never invokes this script."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_PREFIX = "https://huggingface.co/"


def _resolve_model(models_list, model):
    for m in models_list:
        if m["id"] == model:
            return m
    low = model.lower()
    for m in models_list:
        if m["id"].lower() == low:
            return m
    return None


def install(model, cache, local=None):
    models_list = json.loads((ROOT / "data/models.json").read_text(encoding="utf-8"))
    entry = _resolve_model(models_list, model)
    repo = entry.get("artifact") if entry else None
    if not repo:
        raise ValueError(f"No pinned external tokenizer for {model}")
    pin = json.loads((ROOT / "data/artifacts.json").read_text(encoding="utf-8"))[repo]
    url = pin.get("url", f"{HF_PREFIX}{repo}/resolve/{pin['revision']}/tokenizer.json")
    print(f"{repo}@{pin['revision']} ({pin['license']})\n{url}")
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / pin["sha256"]
    if (
        dest.is_file()
        and dest.stat().st_size == pin["bytes"]
        and hashlib.sha256(dest.read_bytes()).hexdigest() == pin["sha256"]
    ):
        return dest
    with tempfile.NamedTemporaryFile(dir=cache, prefix=".lexcount-tmp-", delete=False) as out:
        temp = Path(out.name)
    try:
        if local is None:
            cmd = [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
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
                if "\r" in token or "\n" in token:
                    raise ValueError("HF_TOKEN must not contain newline characters")
                escaped = token.replace("\\", "\\\\").replace('"', '\\"')
                cmd.extend(["--config", "-"])
                curl_input = f'header = "Authorization: Bearer {escaped}"\n'.encode("utf-8")
            cmd.append(url)
            subprocess.run(cmd, input=curl_input, check=True)
        else:
            shutil.copyfile(local, temp)
        if (
            temp.stat().st_size != pin["bytes"]
            or hashlib.sha256(temp.read_bytes()).hexdigest() != pin["sha256"]
        ):
            raise ValueError(f"Tokenizer does not match the pinned bytes for {model}")
        os.replace(temp, dest)
        return dest
    finally:
        temp.unlink(missing_ok=True)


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
        help="Install a local tokenizer.json, including from an authorized gated download",
    )
    args = parser.parse_args()
    if args.cache is None:
        parser.error("--cache DIRECTORY or LEXCOUNT_CACHE is required")
    try:
        print(install(args.model, args.cache, args.file))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"{e}\n")
