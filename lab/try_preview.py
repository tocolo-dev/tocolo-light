"""Compare length rules, V2 and the research preview on one local UTF-8 text."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import audit_runner
import boundary_count
import machine_preview
import preview
from boundary_count import EXACT
from panel_references import model
from profiles import PROFILES, ROOT

LABELS = {
    "bytes4": "UTF-8 bytes / 4",
    "chars4": "Characters / 4",
    "v2fast": "V2 Fast",
    "v2balanced": "V2 Balanced",
    "fast": "Preview Fast",
    "balanced": "Preview Balanced",
    "incremental": "Incremental",
}


def compare(i, raw, *, exact=False, revised=False, candidate=False):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"Expected UTF-8 at byte {error.start}") from None
    paths = (
        machine_preview.filenames(i)
        if candidate
        else preview.filenames(i, revised=revised)
    )
    if not all(path.is_file() for path in paths.values()):
        raise ValueError("Generate preview parameters first. See docs/preview.md")
    if candidate:
        # The older audit harness supplies the V2 and length controls.
        # Get all three candidate counts from the actual embedded CLI so
        # the GLM numeric rule and the streaming code match the archive.
        exe = machine_preview.build(i)
        estimates, _ = audit_runner.predict(i, [text], prefix="machine")
        for key, flags in (
            ("fast", ("--fast",)),
            ("balanced", ()),
            ("incremental", ("--stream",)),
        ):
            value = machine_preview.count(exe, raw, *flags)
            if i not in (16, 22):
                assert value == estimates[key][0]
            estimates[key] = (value,)
    elif revised:
        preview.verify(i, revised=True)
        # Evaluate these same tables using the original six-byte loop.
        # The lab checks the faster loop separately against these counts.
        estimates, _ = audit_runner.predict(i, [text], prefix="technical")
    else:
        estimates, _ = audit_runner.predict(i, [text])
    result = {
        "family": PROFILES[i][0],
        "model": model(i),
        "calibration": "candidate"
        if candidate
        else "revised"
        if revised
        else "original",
        "utf8_bytes": len(raw),
        "characters": len(text),
        "quality": "estimate",
        "estimates": {name: row[0] for name, row in estimates.items()},
    }
    if exact:
        result["reference"] = int(
            subprocess.check_output(
                [boundary_count.build(), "reference", model(i), ROOT / "target/assets"],
                input=raw,
            )
        )
    return result


def display(row):
    truth = row.get("reference")
    print(f"{row['family']}  ·  {row['model']}  ·  {row['utf8_bytes']:,} UTF-8 bytes")
    if truth is not None:
        print(f"Regular Tocolo counted {truth:,} raw text tokens")
    columns = f"{'Difference':>14} {'Absolute error':>16}" if truth is not None else ""
    print(f"{'Method':<21}{'Tokens':>12}{columns}")
    for key, name in LABELS.items():
        if row["calibration"] != "original":
            name = name.replace("Preview", row["calibration"].title())
        value = row["estimates"][key]
        diff = ""
        if truth is not None:
            miss = value - truth
            pct = f"{100 * abs(miss) / truth:.2f}%" if truth else "—"
            diff = f"{miss:>+14,} {pct:>16}"
        print(f"{name:<21}{value:>12,}{diff}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--family", choices=[PROFILES[i][0] for i in EXACT], default="o200k"
    )
    cli.add_argument(
        "--reference",
        action="store_true",
        help="include regular Tocolo using the offline reference cache",
    )
    cli.add_argument("--json", action="store_true")
    editions = cli.add_mutually_exclusive_group()
    editions.add_argument(
        "--revised", action="store_true", help="compare the revised preview"
    )
    editions.add_argument(
        "--candidate",
        action="store_true",
        help="compare the synthetic calibration and numeric guard",
    )
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    if not shutil.which("cargo"):
        os.environ["PATH"] = (
            str(Path.home() / ".cargo/bin") + os.pathsep + os.environ.get("PATH", "")
        )
    if (
        not shutil.which("cargo")
        or not (ROOT / "target/reference/Cargo.lock").is_file()
    ):
        cli.error("Prepare Cargo and the pinned lab checkout first. See lab/README.md")
    idx = next(i for i in EXACT if PROFILES[i][0] == args.family)
    try:
        result = compare(
            idx,
            sys.stdin.buffer.read(),
            exact=args.reference,
            revised=args.revised,
            candidate=args.candidate,
        )
    except (ValueError, FileNotFoundError) as error:
        cli.error(str(error))
    if args.json:
        print(json.dumps(result))
    else:
        display(result)


if __name__ == "__main__":
    main()
