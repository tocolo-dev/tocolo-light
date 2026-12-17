"""Build ready-to-run private Rust CLIs directly from the audited Selective ZIPs."""

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import preview
import selective_preview as package
from boundary_count import EXACT
from energy import digest, put
from preview_catalog import write
from profiles import PROFILES

BIN = package.DIR / "bin"


def make(i, archive, exe):
    files = package.contents(i)
    with tempfile.TemporaryDirectory(dir=preview.FOLDER) as tmp:
        work = Path(tmp) / "package"
        with zipfile.ZipFile(archive) as z:
            assert sorted(z.namelist()) == sorted("package/" + f for f in files)
            for rel, expected in files.items():
                data = z.read("package/" + rel)
                assert data == expected
                put(work / rel, data)
        subprocess.run(
            ["cargo", "build", "--offline", "--locked", "--release", "--quiet"],
            cwd=work,
            check=True,
        )
        src = work / "target/release/light-preview"
        package.smoke(i, src)
        # Replace the executable as a complete file on the destination volume.
        with tempfile.TemporaryDirectory(dir=BIN) as dst:
            staged = Path(dst) / exe.name
            shutil.copy(src, staged)
            staged.replace(exe)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check", action="store_true", help="Verify the saved binaries and checksums"
    )
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    BIN.mkdir(exist_ok=True)
    builds = json.loads(package.REPORT.read_bytes())
    metadata = BIN / "build.json"
    if args.check:
        expected = json.loads(metadata.read_bytes())
        assert expected["source"] == digest(package.REPORT)
        host = expected["host"]
        rust = expected["rust"]
    else:
        host = f"{platform.system()} {platform.release()} {platform.machine()}"
        rust = subprocess.check_output(["rustc", "--version"], text=True).strip()
    result = {"source": digest(package.REPORT), "host": host, "rust": rust, "files": {}}
    guide = f"""# Standalone Rust previews for this computer

These local binaries were built from the verified Selective source archives
using {rust} on {host}. Each one embeds a single family's text tables.
They are internal builds. Run directly from this folder. No model download
or reference tokenizer is needed.

```sh
shasum -a 256 -c SHA256SUMS
printf '%s' 'Please summarize this report and list three next steps for me.' | ./light-o200k --selective
```

Choose `--fast` for Fast, omit the flag for Balanced or use `--stream`
by itself to count a growing input. The command reads all UTF-8 from
stdin, including newlines. Use `--help` for media metadata. Results are
estimates of raw input. Use an exact tokenizer for hard limits.

| Tokenizer family | Executable | Example model | Binary size |
| --- | --- | --- | ---: |
"""
    checks = []
    for i, row in zip(EXACT, builds["archives"], strict=True):
        family = PROFILES[i][0]
        assert family == row["family"]
        archive = package.DIR / f"tocolo-light-selective-{family}.zip"
        assert digest(archive) == row["sha256"]
        exe = BIN / f"light-{family}"
        if args.check:
            assert digest(exe) == expected["files"][exe.name]["sha256"]
        else:
            make(i, archive, exe)
        package.smoke(i, exe)
        sha = digest(exe)
        size = exe.stat().st_size
        result["files"][exe.name] = {
            "bytes": size,
            "sha256": sha,
            "archive": row["sha256"],
        }
        checks.append(f"{sha}  {exe.name}\n")
        guide += f"| `{family}` | [{exe.name}]({exe.name}) | `{row['example_model']}` | {size / 2**20:.2f} MiB |\n"
        print(family, sha, flush=True)
    write(BIN / "SHA256SUMS", "".join(checks).encode(), args.check)
    write(metadata, (json.dumps(result, indent=2) + "\n").encode(), args.check)
    write(BIN / "LOCAL.md", guide.encode(), args.check)
    print(len(checks), "private CLIs verified", flush=True)


if __name__ == "__main__":
    main()
