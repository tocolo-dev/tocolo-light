"""Induce forward and reverse tries using only physically aligned calibration labels."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest
from profiles import PROFILES, ROOT
from world_fit import calibration

DIR = OUT / "pieces"


def build(check, *, dest=DIR, source=calibration, expand=None):
    dest.mkdir(exist_ok=True)
    builder = dest / "induce"
    cmd = ["rustc", "--edition=2024", "-O", "-Dwarnings", ROOT / "lab/piece_build.rs"]
    subprocess.run([*cmd, "--test", "-o", dest / "unit"], check=True)
    subprocess.run([dest / "unit"], check=True)
    subprocess.run([*cmd, "-o", builder], check=True)
    (texts, truth, _), masks = source()
    n = np.asarray(list(map(len, texts)), np.int32)
    metadata = {}
    with TemporaryDirectory(dir=dest) as scratch:
        folder = Path(scratch)
        raw = folder / "bytes"
        raw.write_bytes(b"".join(texts))
        for i in EXACT:
            family = PROFILES[i][0]
            mask, valid = masks(i, n, truth[:, i])
            assert valid.any() == (family != "mistral-legacy")
            outputs = [f"{family}-{name}.bin" for name in ("forward", "reverse")]
            a, b = (folder / name for name in outputs)
            pieces = folder / "parts"
            dump = [pieces] if expand is not None else []
            physical = mask[:-1].astype("u1").tobytes()
            result = subprocess.run(
                [builder, raw, a, b, *dump],
                check=True,
                input=physical,
                stdout=subprocess.PIPE,
            )
            seen, fwd, rev = map(int, result.stdout.split())
            assert bool(seen) == bool(valid.any())
            assert fwd == a.stat().st_size and rev == b.stat().st_size
            info = {
                "rows": int(valid.sum()),
                "pieces": seen,
                "forward_bytes": fwd,
                "reverse_bytes": rev,
            }
            outputs = [a, b]
            if expand is not None:
                variants = expand(i, pieces.read_bytes())
                if variants:
                    assert all(2 <= len(t) <= 64 for t in variants)
                    extended = folder / "augmented"
                    extended.write_bytes(raw.read_bytes() + b"".join(variants))
                    added = b"".join(b"\x01" + bytes(len(t) - 1) for t in variants)
                    c = folder / f"{family}-expanded.bin"
                    result = subprocess.run(
                        [builder, extended, c, folder / "unused"],
                        check=True,
                        input=physical + added,
                        stdout=subprocess.PIPE,
                    )
                    size, fwd, _ = map(int, result.stdout.split())
                    assert size == seen + len(variants)
                    assert fwd == c.stat().st_size
                    info.update(variants=len(variants), expanded_bytes=fwd)
                    outputs.append(c)
            for file in outputs:
                target = dest / file.name
                if check:
                    assert digest(file) == digest(target)
                else:
                    file.replace(target)
            print(family, info, flush=True)
            metadata[family] = info
    output = dest / "summary.json"
    if check:
        assert json.loads(output.read_bytes()) == metadata
    else:
        output.write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build(cli.parse_args().check)
