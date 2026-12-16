"""Check both Python wheels against Rust and time equivalent calls on Dolly."""

import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from hashlib import sha256
from pathlib import Path

from profiles import PROFILES, ROOT

LAB = ROOT / "target/lab"
MODES = ("balanced", "fast", "full", "tiny")


def measure(texts, function):
    def one_pass():
        start = time.perf_counter_ns()
        if function is None:
            total = sum((len(text) + 3) // 4 for text in texts)
        else:
            total = sum(function(text) for text in texts)
        elapsed = time.perf_counter_ns() - start
        assert total > 0
        return elapsed / len(texts)

    for _ in range(3):
        one_pass()
    return round(statistics.median(one_pass() for _ in range(11)), 2)


def verify(module):
    names = [family for family, _, _ in PROFILES]
    if list(module.families()) != names:
        raise ValueError("Profile order changed")
    counters = [module.Estimator(name, mode).tokens for mode in MODES for name in names]
    record = struct.Struct(f"<{len(counters)}Q")
    comparisons = 0
    datasets = json.loads((ROOT / "docs/datasets.json").read_bytes())
    for name in ("test", "external", "long", "english"):
        folder = LAB / name
        raw = (folder / "texts.jsonl").read_bytes()
        if sha256(raw).hexdigest() != datasets["corpora"][name]["texts"]:
            raise ValueError(f"Unexpected data in {name}")
        with (folder / "pred.bin").open("rb") as binary:
            for i, line in enumerate(raw.splitlines()):
                text = json.loads(line)
                labels = record.unpack(binary.read(record.size))
                if tuple(f(text) for f in counters) != labels:
                    raise ValueError(f"Python and Rust disagree at {name}/{i}")
                comparisons += len(counters)
            if binary.read(1):
                raise ValueError("Extra Rust predictions")
    return comparisons


def benchmark(module, accelerated):
    folder = LAB / "english"
    texts = [
        json.loads(line) for line in (folder / "texts.jsonl").read_bytes().splitlines()
    ]
    labels = [int(line.split()[0]) for line in (folder / "labels.tsv").open()]
    if len(texts) != 29748 or len(labels) != len(texts):
        raise ValueError("Unexpected English data")
    assert accelerated == (module._accelerator is not None)
    counters = {k: module.Estimator("gpt-4o", k).tokens for k in MODES}
    if accelerated:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        counters["inline4"] = None
        counters["chars4"] = lambda s: (len(s) + 3) // 4
        counters["tiktoken"] = lambda s: len(encoding.encode_ordinary(s))
        if any(
            counters["tiktoken"](s) != n for s, n in zip(texts, labels, strict=True)
        ):
            raise ValueError("Unexpected reference counts")
    # Warm the strings' UTF-8 caches before measuring either package.
    for text in texts:
        counters["tiny"](text)
    result = {}
    for key, low, high in [
        ("all", 0, sys.maxsize),
        ("short", 0, 20),
        ("long", 100, sys.maxsize),
    ]:
        docs = [s for s, n in zip(texts, labels, strict=True) if low <= n < high]
        result[key] = {
            "texts": len(docs),
            **{k: measure(docs, f) for k, f in counters.items()},
        }
    return result


def worker(filename):
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
        with zipfile.ZipFile(filename) as archive:
            archive.extractall(directory)
        sys.path.insert(0, directory)
        import tocolo_light as light

        if not Path(light.__file__).is_relative_to(directory):
            raise ValueError("Unexpected Python package")
        count = verify(light)
        timings = benchmark(light, "-abi3-" in filename)
        print(json.dumps({"calls_verified": count, "timings": timings}))


def main():
    import tiktoken

    sys.path.insert(0, str(ROOT / "scripts"))
    from package import DIST, VERSION, host_tag

    env = os.environ.copy()
    env.pop("TOCOLO_LIGHT_LIBRARY", None)
    results = {"python": platform.python_version(), "tiktoken": tiktoken.__version__}
    for backend, tag in (("abi3", "cp310-abi3"), ("ctypes", "py3-none")):
        name = DIST / f"tocolo_light-{VERSION}-{tag}-{host_tag()}.whl"
        data = subprocess.check_output([sys.executable, __file__, name], env=env)
        results[backend] = json.loads(data)
        print(backend, results[backend], flush=True)
    (LAB / "python-timings.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(sys.argv[1])
    else:
        main()
