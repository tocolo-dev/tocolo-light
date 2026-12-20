"""Diagnostic for lazy embedded weights versus reading the entire pack at setup."""

import argparse
import json
import os
import subprocess
from collections import defaultdict
from statistics import median

import energy
from build import digest, put
from cache_lab import HERE, LAB, OUT, PILOT, csv_out, json_out
from compare import CRATE
from evaluate import reference, verify
from fresh import input_file
from isolated import SingleGate
from labels import PROFILES, model

DIR = LAB / "launch"
EXE = CRATE / "target/release/sweep"
OPS = ("regular", "segmented", "compact", "embedded", "sel")
GROUPS = ("clinc", "mixed", "long")
BLOCKS = 4


def build():
    verify()
    template = (HERE / "compare.rs").read_text()
    marker = '        "compact" => {'
    assert template.count(marker) == 1
    choices = "".join(
        f'  {i} => include_bytes!("../../../packs/{PROFILES[i][0]}.tlc"),\n'
        for i in PILOT
    )
    source = (
        """
        "embedded" => {
            let p=Estimator::new(model).unwrap().profile();
            let bytes: &[u8; Compact::WEIGHT_BYTES] = match p.index() {
                """
        + choices
        + """
                _ => unreachable!(),
            };
            let c=Compact::from_weights(black_box(bytes)).unwrap();
            assert_eq!(p,c.profile());
            serve(args,&[("embedded",&|s|c.tokens(s))],start);
        }
"""
    )
    put(CRATE / "src/bin/sweep.rs", template.replace(marker, source + marker).encode())
    flags = ["-j1", "--release", "--offline", "--locked", "--bin", "sweep"]
    subprocess.run(["cargo", "build", *flags], cwd=CRATE, check=True)
    subprocess.run(
        ["cargo", "clippy", *flags, "--", "-D", "warnings"], cwd=CRATE, check=True
    )


def once(paths, counts, i, block):
    rows = []
    for j, path in enumerate(paths):
        offset = (PILOT.index(i) + block + j) % len(OPS)
        row = {}
        for k in OPS[offset:] + OPS[:offset]:
            with energy.worker(str(EXE), [path], k + ":" + model(i)) as (_, n, cmd):
                assert n == 1
                first = cmd(k, 1)
                second = cmd(k, 1)
                setup = cmd("setup", 0)
                truth = counts["compact" if k == "embedded" else k]
                assert cmd(k, 0) == [truth[block * len(OPS) + j]]
                row[k] = [setup, first, second, setup + first]
        rows.append(row)
    return {"samples": rows}


def run(measure):
    verify()
    gate = SingleGate(OUT / (os.environ["MONITOR"] + ".jsonl")) if measure else None
    binary = digest(EXE)
    values = defaultdict(list)
    for block in range(BLOCKS):
        for g in GROUPS:
            source = input_file(g)
            texts = json.loads(source.read_bytes())
            paths = []
            for j in range(len(OPS)):
                index = block * len(OPS) + j
                path = DIR / f"inputs/{g}-{index}.json"
                if measure:
                    json_out(path, [texts[index]])
                assert json.loads(path.read_bytes()) == [texts[index]]
                paths.append(path)
            for i in PILOT[block:] + PILOT[:block]:
                job = {
                    "group": g,
                    "profile": i,
                    "block": block,
                    "binary": binary,
                    "inputs": digest(source),
                    "methods": list(OPS),
                }
                dest = DIR / f"{g}-{i}-{block}.json"
                if measure and not dest.exists():
                    counts = reference(False, g, i)
                    data = gate.run(
                        lambda paths=paths, counts=counts, i=i, block=block: once(
                            paths, counts, i, block
                        )
                    )
                    json_out(dest, dict(job=job, **data))
                    print("accepted", g, i, block, flush=True)
                trial = json.loads(dest.read_bytes())
                assert trial["job"] == job
                for row in trial["samples"]:
                    for k in OPS:
                        values[g, i, k].append(row[k])
    rows = []
    for (g, i, k), samples in sorted(values.items()):
        assert len(samples) == len(OPS) * BLOCKS
        setup, first, second, total = zip(*samples, strict=True)
        rows.append(
            {
                "group": g,
                "profile": i,
                "method": k,
                "starts": len(samples),
                "setup_ns": median(setup),
                "first_ns": median(first),
                "second_ns": median(second),
                "total_ns": median(total),
                "p90_total_ns": sorted(total)[len(total) * 9 // 10 - 1],
            }
        )
    csv_out("launch.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "measure", "report"))
    op = p.parse_args().op
    if not __debug__:
        raise RuntimeError("Enable checks")
    if op == "build":
        build()
    else:
        run(op == "measure")
