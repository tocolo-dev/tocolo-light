"""Benchmark both libraries serially on identical inputs with warm counters."""

import os
import shutil
import subprocess
from statistics import median

from profiles import REF, ROOT
from reference import prepare


def run():
    prepare()
    (REF / "examples/bench_input").mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "lab/speed.rs", REF / "examples/light_bench.rs")
    shutil.copyfile(
        ROOT / "examples/bench_input/mod.rs", REF / "examples/bench_input/mod.rs"
    )
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--example",
            "light_bench",
            "--no-default-features",
            "--features",
            "bundled-openai,portable-spm,fs,simd",
        ],
        cwd=REF,
        check=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(REF / "target")),
    )
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--example", "speed"],
        cwd=ROOT,
        check=True,
    )
    output = ROOT / "target/lab/speed.tsv"
    output.parent.mkdir(exist_ok=True)
    english = ROOT / "target/lab/english/texts.bin"
    inputs = [english] if english.exists() else []
    paths = [
        ROOT / "target/release/examples/speed",
        REF / "target/release/examples/light_bench",
    ]
    results = {}
    for round_id in range(3):
        for binary in paths if round_id % 2 == 0 else paths[::-1]:
            values = subprocess.check_output([binary, *inputs], text=True)
            for line in values.splitlines():
                if line.startswith("kind\t"):
                    continue
                group, size, method, center, high = line.split("\t")
                results.setdefault((group, size, method), []).append(
                    (float(center), float(high))
                )
    with output.open("w") as out:
        print("kind", "bytes", "method", "median_ns", "p90_ns", sep="\t", file=out)
        for keys, batches in results.items():
            if len(batches) != 3:
                raise ValueError(f"Incomplete timing series for {keys}")
            mid, high = map(median, zip(*batches, strict=True))
            print(*keys, f"{mid:.2f}", f"{high:.2f}", sep="\t", file=out)
    print(output.read_text())


if __name__ == "__main__":
    run()
