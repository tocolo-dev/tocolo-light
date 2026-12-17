"""Measure elapsed time and macOS task energy on prepared, paired inputs."""

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time
from contextlib import contextmanager

from profiles import BASE, ROOT
from v2_benchmark import DATA, FRESH, TOKENX_SHA, inputs, native

OUT = DATA / "energy"
MODEL = "gpt-4o"
GROUPS = {
    "mix": FRESH,
    "512": ("t512",),
    "8192": ("grouped8192", "interleaved8192"),
    "32000": ("grouped32000", "interleaved32000"),
    "128000": ("grouped128000", "interleaved128000"),
}
PUBLIC = ("floor", "bytes4", "chars4", "v1", "tiny", "fast", "balanced", "full")
TRIALS = (
    "dense512",
    "dense1024",
    "dense2048",
    "wide",
    "switch256",
    "switch512",
    "middle",
)
REFERENCE = ("regular", "sampled")
PROCESSES = 3
ROUNDS = 5
MILLIS = 100
FIELDS = ("energy_nj", "cpu_ns", "instructions", "cycles")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(file, payload):
    if not file.exists() or file.read_bytes() != payload:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(payload)


def private_crate(
    folder, *, boundary=False, stride=False, modules=(), extensions=(), exposed=()
):
    # Only this ignored crate sees experimental code. No features or APIs
    # are added to the library used by consumers.
    light = folder / "light"
    manifest = (ROOT / "Cargo.toml").read_bytes().split(b"[workspace]")[0]
    put(light / "Cargo.toml", manifest)
    extra = (
        (("boundary",) if boundary else ()) + (("stride",) if stride else ()) + modules
    )
    assert len(set(extra)) == len(extra)
    assert all(parent in extra for parent, _ in extensions)
    assert set(exposed).issubset(extensions)
    for source in [ROOT / "build.rs", *(ROOT / "src").rglob("*")]:
        if not source.is_file():
            continue
        data = source.read_bytes()
        if source == ROOT / "src/v2/mod.rs":
            data += b"\nmod experiments;\n"
            for module in extra:
                data += f"pub mod {module};\n".encode()
        put(light / source.relative_to(ROOT), data)
    put(light / "src/v2/experiments.rs", (ROOT / "lab/energy_caps.rs").read_bytes())
    # Write each file once, in final form, so repeated lab CLI calls can
    # reuse Cargo's release build without touching the source timestamps.
    for module in extra:
        data = (ROOT / f"lab/{module}.rs").read_bytes()
        for parent, name in extensions:
            if parent == module:
                put(
                    light / f"src/v2/{module}/{name}.rs",
                    (ROOT / f"lab/{name}.rs").read_bytes(),
                )
                visibility = "pub " if (parent, name) in exposed else ""
                data += f"\n{visibility}mod {name};\n".encode()
        put(light / f"src/v2/{module}.rs", data)
    return light


def build():
    folder = OUT / "native"
    light = private_crate(folder)
    for key in ("parallel", "serial"):
        exe = native(key == "parallel", folder=folder, light=light, source="energy.rs")
        shutil.copy2(exe, OUT / key)


def meter():
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise RuntimeError("CPU energy requires macOS on Apple silicon")
    OUT.mkdir(parents=True, exist_ok=True)
    lib = OUT / "meter.dylib"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-dynamiclib",
            ROOT / "lab/energy_meter.c",
            "-o",
            lib,
        ],
        check=True,
    )
    read = ctypes.CDLL(str(lib)).read_usage
    read.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
    read.restype = ctypes.c_int

    def sample(pid):
        values = (ctypes.c_uint64 * len(FIELDS))()
        status = read(pid, values)
        if status:
            raise OSError(status, os.strerror(status))
        return list(values)

    return sample


@contextmanager
def worker(key, files, model=MODEL):
    if key == "node":
        peer = DATA / "tokenx/tokenx.mjs"
        if digest(peer) != TOKENX_SHA:
            raise ValueError("Stage TokenX 2.2.1 with lab/tokenx.py")
        cmd = ["node", ROOT / "lab/energy_tokenx.mjs", peer]
    else:
        cmd = [OUT / key, model]
    child = subprocess.Popen(
        [*cmd, *files],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    )

    def command(op, n):
        print(op, n, file=child.stdin, flush=True)
        return json.loads(child.stdout.readline())

    with child:
        size = json.loads(child.stdout.readline())
        try:
            yield child.pid, size, command
        finally:
            child.stdin.close()
    if child.returncode:
        raise RuntimeError(f"{key} worker failed with {child.returncode}")


def operations(key, group):
    if key == "node":
        return ("tokenx",)
    if key == "serial":
        return REFERENCE
    # Beyond 512 B both switches always use the same Fast path.
    trials = (
        TRIALS
        if group == "mix"
        else tuple(k for k in TRIALS if not k.startswith("switch"))
    )
    return PUBLIC + trials + REFERENCE


def measure(group, key, index, read, rounds, millis):
    return observe(
        group,
        key,
        index,
        read,
        rounds,
        millis,
        list(inputs(GROUPS[group])),
        operations(key, group),
    )


def observe(group, key, index, read, rounds, millis, files, methods, model=MODEL):
    methods = list(methods)
    rng = random.Random(62081 + index)
    result = {
        "group": group,
        "model": model,
        "reference": BASE,
        "key": key,
        "files": {p.name: digest(p) for p in files},
        "index": index,
        "millis": millis,
        "rounds": rounds,
        "measurements": [],
        "counts": {},
    }
    print(group, key, index, flush=True)
    with worker(key, files, model) as (pid, size, command):
        if key not in ("node", "serial") and not command("verify", 0):
            raise ValueError("Cap control mismatch")
        rates = {}
        for op in methods:
            counts = command(op, 0)
            if len(counts) != size:
                raise ValueError("Missing counts")
            result["counts"][op] = counts
            reps = 1
            while (elapsed := command(op, reps)) < 5_000_000:
                reps *= 2
            rates[op] = elapsed / reps
        # The idle check captures any background worker or runtime activity.
        time.sleep(0.025)
        idle = read(pid)
        time.sleep(0.050)
        result["idle_50ms_nj"] = read(pid)[0] - idle[0]
        for trial in range(rounds):
            rng.shuffle(methods)
            for op in methods:
                # Short unmetered warmup with the same code and data. Let
                # worker threads go idle between samples to isolate each op.
                command(op, max(1, round(10_000_000 / rates[op])))
                time.sleep(0.005)
                reps = max(1, math.ceil(millis * 1e6 / rates[op]))
                before = read(pid)
                elapsed = command(op, reps)
                time.sleep(0.005)
                after = read(pid)
                delta = [b - a for a, b in zip(before, after, strict=True)]
                if min(delta) <= 0 or elapsed <= 0:
                    raise RuntimeError(f"Invalid task counters for {op}: {delta}")
                rates[op] = elapsed / reps
                result["measurements"].append(
                    {
                        "trial": trial,
                        "op": op,
                        "reps": reps,
                        "wall_ns": elapsed,
                        **dict(zip(FIELDS, delta, strict=True)),
                    }
                )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("build", "pilot", "measure"))
    args = parser.parse_args()
    build()
    if args.task == "build":
        return
    pilot = args.task == "pilot"
    folder = OUT / args.task
    folder.mkdir(parents=True, exist_ok=True)
    read = meter()
    for index in range(1 if pilot else PROCESSES):
        groups = ["mix", "128000"] if pilot else list(GROUPS)
        for group in groups[index:] + groups[:index]:
            keys = ["parallel", "serial", "node"]
            for key in keys[index:] + keys[:index]:
                data = measure(
                    group,
                    key,
                    index,
                    read,
                    1 if pilot else ROUNDS,
                    25 if pilot else MILLIS,
                )
                file = folder / f"{group}-{key}-{index}.json"
                file.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
