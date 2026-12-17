"""Compare estimates with the local tokenizer on a stream of UTF-8 JSON strings."""

import argparse
import json
import subprocess
import sys

import policy_benchmark as study
from boundary_count import EXACT
from energy import digest
from panel_references import model
from profiles import PROFILES
from scorecard import LABELS, table

FAMILIES = {PROFILES[i][0]: i for i in EXACT}
ROWS = (
    "bytes4",
    "chars4",
    "direct4",
    "through128",
    "next_fast",
    "blocks",
    "next_balanced",
    "policy_fast",
    "policy_shared",
    "policy_detailed",
    "selective",
    "sampled",
)


def command(family):
    # A comparison requires only this family's frozen parameters and the
    # isolated executable. Do not rebuild anything or touch a remote service.
    if not study.EXE.is_file() or not study.FROZEN.is_file():
        raise ValueError("Prepare the private Rust worker first. See lab/POLICY.md")
    saved = json.loads(study.FROZEN.read_bytes())
    i = FAMILIES[family]
    if (
        digest(study.EXE) != saved["executable"]
        or study.weights(i) != saved["parameters"][family]
    ):
        raise ValueError("The local build or parameters differ from the frozen worker")
    return [study.EXE, "exact:" + model(i), "--workload"]


def measure(family, source):
    child = subprocess.run(
        command(family),
        stdin=source,
        capture_output=True,
        check=False,
    )
    if child.returncode == 2:
        raise ValueError(child.stderr.decode("utf8", "replace").strip())
    if child.returncode:
        raise ValueError(
            "The local comparison failed. Verify the pinned reference and assets."
        )
    result = json.loads(child.stdout)
    if set(result["methods"]) != set(ROWS):
        raise ValueError("Unexpected method list from the comparison worker")
    return {**result, "family": family, "reference_model": model(FAMILIES[family])}


def pct(number):
    return "—" if number is None else f"{number:.2f}%"


def display(data):
    n = data["counts_20_plus"]
    print(
        f"{data['texts']:,} texts · {data['utf8_bytes']:,} UTF-8 bytes · {data['family']}"
    )
    print(
        f"Regular Tocolo counted {data['reference_tokens']:,} raw tokens "
        f"using the pinned {data['reference_model']} tokenizer."
    )
    rows = []
    for key in ROWS:
        d = data["methods"][key]
        rows.append(
            [
                LABELS[key],
                pct(d["wape"]),
                pct(d["bias_pct"]),
                pct(d["within_1_under_20"]),
                pct(d["within_5_pct_20_plus"]),
                str(d["under_by_over_10_pct_20_plus"]) if n else "—",
            ]
        )
    print()
    table(
        ["Estimate", "Error", "Bias", "Short ±1", "Long ±5%", "Long >10% under"], rows
    )
    print(
        "\nError sums absolute misses divided by actual tokens. Negative bias means undercounting."
    )
    print(
        f"Short means under 20 tokens. Long covers {n:,} texts with 20 or more tokens."
    )
    print(
        "The last column counts inputs. A dash means there were no applicable observations."
    )


def main():
    cli = argparse.ArgumentParser(
        description=__doc__,
        epilog="Supply one JSON string per line on stdin. Embedded newlines must be escaped. No chat framing.",
    )
    cli.add_argument("--family", choices=tuple(FAMILIES), default="o200k")
    cli.add_argument("--json", action="store_true", help="Return numeric aggregates")
    args = cli.parse_args()
    try:
        report = measure(args.family, sys.stdin.buffer)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    main()
