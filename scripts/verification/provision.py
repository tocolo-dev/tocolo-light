"""Fetch each distinct public artifact once. Fall back to other pinned origins for identical bytes."""

import argparse
import json
import os
import sys
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_tokenizer import _verify_file, install
from common import read, write


# Public distributions tested only as byte-identical sources for these exact pins.
MIRRORS = {
    "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4": "NousResearch/Meta-Llama-3.1-8B-Instruct/resolve/d10aef7999a2b5ba950ab3974312feeedbfe0b77/tokenizer.json",
    "6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b": "unsloth/Llama-3.3-70B-Instruct/resolve/99cd0d2c829e92a67c844f9144c2509632e5c87f/tokenizer.json",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    # This research uses public evidence only.
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    pins = json.loads((ROOT / "data/artifacts.json").read_text())
    origins = defaultdict(list)
    for name, pin in pins.items():
        origins[pin["sha256"]].append(name)

    receipt = args.cache.parent / "artifact-origins.json"
    previous = read(receipt) if receipt.exists() else {}

    def fetch(item):
        digest, names = item
        if _verify_file(args.cache / digest, pins[names[0]]["bytes"], digest):
            row = {"status": "passed", "access": "verified_cache"}
            if digest in previous:
                row["last_observed_download"] = previous[digest]
            return digest, row
        errors = []
        for name in names:
            try:
                install(name, args.cache)
                return digest, {
                    "status": "passed",
                    "access": "download",
                    "origin": name,
                    "primary_errors": errors,
                }
            except Exception as exc:
                errors.append({"origin": name, "error": str(exc)})
        if digest in MIRRORS:
            url = "https://huggingface.co/" + MIRRORS[digest]
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    file = Path(tmp) / "tokenizer.json"
                    subprocess.run(
                        [
                            "curl",
                            "--disable",
                            "-fsSL",
                            "--proto",
                            "=https",
                            "--proto-redir",
                            "=https",
                            "--max-time",
                            "120",
                            "-o",
                            str(file),
                            url,
                        ],
                        check=True,
                    )
                    install(names[0], args.cache, local=file)
                return digest, {
                    "status": "passed",
                    "origin": url,
                    "access": "download",
                    "primary_errors": errors,
                }
            except Exception as exc:
                errors.append({"origin": url, "error": str(exc)})
        return digest, {"status": "unavailable", "attempts": errors}

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = dict(pool.map(fetch, origins.items()))
    for digest, row in results.items():
        if row.get("access") == "download":
            previous[digest] = row["origin"]
    write(receipt, previous)
    write(args.output, results)
    return int(any(row["status"] != "passed" for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
