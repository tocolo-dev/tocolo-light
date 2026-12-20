"""Measure concurrent CPU use of the offline Rust solver on macOS."""

import argparse
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path

import adapt_fit as fit
import adapt_inputs as inputs
import energy
from build import digest
from first_pass import meter


def used():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def observe(read, cmd):
    cpu = used()
    start = time.monotonic()
    samples = []
    with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True) as child:
        while child.poll() is None:
            before = time.monotonic()
            try:
                cpu_ns = read(child.pid)[energy.FIELDS.index("cpu_ns")]
            except OSError:
                if child.poll() is None:
                    raise
                break
            samples.append((before, cpu_ns, time.monotonic()))
            time.sleep(0.025)
        if child.wait():
            raise RuntimeError(child.stderr.read())
    end = time.monotonic()
    total = used() - cpu
    # Use the *outer* endpoints of each interval to bound sampling skew.
    windows = [
        (b[1] - a[1]) * 1e-9 / (b[2] - a[0])
        for a, b in zip(samples, samples[10:])
        if b[0] - a[2] >= 0.24
    ]
    print(
        f"wall_s={end - start:.3f}"
        f" cpu_s={total:.3f} mean_cores={total / (end - start):.2f}"
        f" windows={len(windows)} busiest_cores={max(windows, default=0):.2f}",
        flush=True,
    )


def run(read, jobs):
    with tempfile.TemporaryDirectory(dir=fit.ROOT) as work:
        cmd = [
            inputs.OUT / "solver",
            fit.DATA,
            fit.BASE,
            work,
            str(jobs),
            *fit.VARIANTS,
        ]
        observe(read, cmd)
        files = [*fit.VARIANTS, "errors"]
        for k in files:
            assert digest(Path(work) / (k + ".bin")) == digest(fit.path(k))
        print(f"jobs={jobs} outputs={len(files)} all identical", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--runs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1 or args.runs < 1:
        raise ValueError("Enable checks and use positive job and run counts")
    fit.verify()
    read = meter()
    for _ in range(args.runs):
        run(read, args.jobs)
