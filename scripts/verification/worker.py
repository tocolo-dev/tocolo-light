"""Run one in-process verification lane. Launch via run.py for isolation and provenance."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from common import ROOT, read, require, sha, write


def fetch_reference(refs, pin):
    name, digest = pin["file"], pin["sha256"]
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name), "invalid reference name")
    require(re.fullmatch(r"[0-9a-f]{64}", digest), f"invalid reference SHA-256: {name}")
    require(pin["url"].startswith("https://"), f"expected HTTPS reference: {name}")
    path = refs / name
    require(not path.is_symlink(), f"symlink in reference cache: {name}")
    if path.is_file() and sha(path) == digest:
        return
    # Keep incomplete or unverified data out of the cache, even on failure.
    with tempfile.TemporaryDirectory(dir=refs) as temp:
        staged = Path(temp) / "download"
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
                "--retry",
                "2",
                *(["--max-filesize", "1000000"] if name.startswith("request-") else []),
                "-o",
                str(staged),
                "--",
                pin["url"],
            ],
            check=True,
        )
        require(sha(staged) == digest, f"reference digest differs: {name}")
        staged.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "lane",
        choices=(
            "inventory",
            "inventory-hf",
            "contracts",
            "closed",
            "performance",
            "packages",
            "fetch-references",
            "fetch-pr",
            "mutations",
        ),
    )
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    out = args.directory.resolve()
    cache, refs = out / "assets", out / "references"
    if args.lane in ("inventory", "inventory-hf"):
        from inventory import run

        result = run(cache)
    elif args.lane == "contracts":
        from contracts import run

        result = run(cache, refs)
    elif args.lane == "closed":
        from closed import run

        result = run(cache, refs)
    elif args.lane == "performance":
        from performance import run

        result = run(cache)
    elif args.lane == "packages":
        from packages import run

        result = run(cache)
    elif args.lane == "mutations":
        from mutations import run
        from run import kani_environment

        result = run(out, kani_environment(out))
    else:
        import tiktoken
        from accuracy import observed_digest
        from closed import data

        refs.mkdir(exist_ok=True)
        for pin in read(ROOT / "verification/references.json"):
            if args.lane == "fetch-pr" and not pin["file"].startswith(
                ("qwen", "processor_")
            ):
                continue
            fetch_reference(refs, pin)
        for name in ("cl100k_base", "o200k_base"):
            tiktoken.get_encoding(name)
        if args.lane == "fetch-pr":
            write(
                out / "fetch-pr.json",
                {"status": "passed", "scope": "pinned text/processor references"},
            )
            return
        _, samples, routes = data(cache, refs, fetch=True)
        result = {
            "distinct_inputs": len(set(samples.values())),
            "routes": {
                k: (
                    {"status": "unavailable", "error": v["error"]}
                    if "error" in v
                    else {
                        "status": "passed",
                        "observations": len(v),
                        "observed_sha256": observed_digest(v),
                    }
                )
                for k, v in routes.items()
            },
        }
    write(out / (args.lane + ".json"), result)


if __name__ == "__main__":
    main()
