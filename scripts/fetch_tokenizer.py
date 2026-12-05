"""Provision one pinned tokenizer. Counting never invokes this script."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def install(model, cache, local=None):
    models = {m["id"]: m for m in json.loads((ROOT / "data/models.json").read_text())}
    repo = models.get(model, {}).get("artifact")
    if not repo:
        raise ValueError(f"No pinned external tokenizer for {model}")
    pin = json.loads((ROOT / "data/artifacts.json").read_text())[repo]
    print(
        f"{repo}@{pin['revision']} ({pin['license']})\nhttps://huggingface.co/{repo}/tree/{pin['revision']}"
    )
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / pin["sha256"]
    if (
        dest.is_file()
        and hashlib.sha256(dest.read_bytes()).hexdigest() == pin["sha256"]
    ):
        return dest
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as out:
        temp = Path(out.name)
    try:
        if local is None:
            url = f"https://huggingface.co/{repo}/resolve/{pin['revision']}/tokenizer.json"
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--fail",
                    "--location",
                    "--retry",
                    "2",
                    "--max-time",
                    "120",
                    "--silent",
                    "--show-error",
                    "-o",
                    str(temp),
                    url,
                ],
                check=True,
            )
        else:
            import shutil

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
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--file",
        type=Path,
        help="Install a local tokenizer.json, including from an authorized gated download",
    )
    args = parser.parse_args()
    try:
        print(install(args.model, args.cache, args.file))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"{e}\n")
