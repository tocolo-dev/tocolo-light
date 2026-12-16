"""Keep the cgo and SwiftPM headers self-contained, or check them for drift."""

import argparse
from pathlib import Path

BINDINGS = Path(__file__).resolve().parents[1] / "bindings"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    header = (BINDINGS / "include/tocolo_light.h").read_bytes()
    for subdir in ["go", "swift/Sources/CTocoloLight"]:
        path = BINDINGS / subdir / "tocolo_light.h"
        if args.check:
            if path.read_bytes() != header:
                raise SystemExit(f"{path} is stale. Run python3 scripts/headers.py")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(header)


if __name__ == "__main__":
    main()
