"""Assemble one or more model-specific Light coefficient packs, entirely offline."""

import argparse
import hashlib
import json

from build import HERE, OUT, PROJECT, digest, put
from labels import DATA, EXACT, PROFILES

ROOT = OUT / "packs"


def checked(path, expected):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError(f"Unexpected coefficients for {path}")
    return b


def pack(i, check):
    name = PROFILES[i][0]
    machine = json.loads((PROJECT / "lab/machine_parameters.json").read_bytes())
    five = json.loads((HERE / "results/coefficients.json").read_bytes())
    words = json.loads((HERE / "segment_parameters.json").read_bytes())
    base = checked(
        DATA / "target/lab/boundary" / f"machine-corrected-{name}.bin",
        machine[name]["machine-corrected"],
    )
    table = f"front-4-{name}.bin"
    adjustment = checked(OUT / "distilled" / table, five[table])
    counts = checked(
        OUT / "word_counts" / f"{name}.bin", words["profiles"][name]["sha256"]
    )
    raw = b"TLW1" + bytes([i, 0, 0, 0]) + base[: 1 << 24] + adjustment + counts
    assert len(raw) == 8 + (36 << 20)
    path = ROOT / (name + ".tlw")
    if check:
        assert raw == path.read_bytes(), path
    else:
        put(path, raw)
    result = digest(path)
    print(path.name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("profiles", nargs="*")
    args = parser.parse_args()
    ids = {PROFILES[i][0]: i for i in EXACT}
    if not __debug__ or set(args.profiles) - set(ids):
        parser.error("Use checks and one or more independently labeled profiles")
    result = {name: pack(ids[name], args.check) for name in args.profiles or ids}
    path = HERE / "segment_packs.json"
    if args.check or args.profiles:
        pinned = json.loads(path.read_bytes())
        assert all(pinned[k] == v for k, v in result.items())
    else:
        put(path, (json.dumps(result, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
