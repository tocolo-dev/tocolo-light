"""Compare warm-count algorithms on one raw UTF-8 input using the local Rust lab."""

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

from boundary_labels import OUT
from energy import private_crate
from profiles import PROFILES, ROOT
from v2_benchmark import native

DIR = OUT / "profiles"
EXACT = tuple(i for i, p in enumerate(PROFILES) if p[2] == "exact")
TABLES = ("direct8", "paired", "corrected8")
COLUMNS = (
    "fast",
    "balanced",
    *TABLES,
    "switch512",
    "direct_auto",
    "corrected_auto",
    "corrected8k",
)
SHOW = {
    "chars4": "Unicode characters / 4",
    "fast": "Current Fast",
    "balanced": "Current Balanced",
    "switch512": "512-byte switch",
    "stride3": "Three-byte stride",
    "direct_auto": "Direct, adaptive sample",
    "corrected_auto": "Corrected, adaptive sample",
}


def build():
    if not shutil.which("cargo"):
        cargo_bin = Path.home() / ".cargo/bin"
        if not shutil.which("cargo", path=str(cargo_bin)):
            raise SystemExit("Cargo is required to build the offline Rust lab")
        os.environ["PATH"] = str(cargo_bin) + os.pathsep + os.environ.get("PATH", "")
    folder = DIR / "native"
    return native(
        False,
        folder=folder,
        light=private_crate(folder, boundary=True, stride=True),
        source="boundary_families.rs",
    )


def count(family, reference=False, as_json=True):
    model = next(PROFILES[i][1] for i in EXACT if PROFILES[i][0] == family)
    for name in TABLES:
        if not (OUT / f"{name}-{family}.bin").is_file():
            raise SystemExit(f"Stage tables for {family} first. See lab/README.md")
    text = sys.stdin.buffer.read()
    try:
        scalar_count = len(text.decode("utf-8"))
    except UnicodeDecodeError as e:
        raise SystemExit(f"Expected UTF-8 at byte {e.start}") from None
    exe = build()
    stride = (OUT / f"stride3-{family}.bin").is_file()
    columns = COLUMNS + (("stride3", "stride3_small") if stride else ())
    source = "-stride" if stride else "-"
    data = subprocess.check_output([exe, "score", model, OUT, source], input=text)
    values = struct.unpack(f"<{len(columns)}Q", data)
    estimates = dict(zip(columns, values, strict=True))
    estimates["chars4"] = (scalar_count + 3) // 4
    result = {"family": family, "bytes": len(text), "estimates": estimates}
    truth = None
    if reference:
        truth = int(
            subprocess.check_output(
                [exe, "reference", model, ROOT / "target/assets"], input=text
            )
        )
        result["reference"] = truth
    if as_json:
        print(json.dumps(result))
        return
    print(f"{family}   {len(text):,} UTF-8 bytes")
    if truth is not None:
        print(f"Regular Tocolo   {truth:,} tokens")
    print(f"{'Method':<29} {'Estimate':>10}" + ("    Difference" if reference else ""))
    for key, name in SHOW.items():
        if key in estimates:
            value = estimates[key]
            suffix = f"{value - truth:>+14,}" if reference else ""
            print(f"{name:<29} {value:>10,}{suffix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    parser.add_argument(
        "--reference", action="store_true", help="also run the local exact tokenizer"
    )
    parser.add_argument(
        "--json", action="store_true", help="return all experimental estimates"
    )
    args = parser.parse_args()
    count(args.family, args.reference, args.json)
