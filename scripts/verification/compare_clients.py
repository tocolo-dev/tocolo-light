"""Compare local Python count workloads on prepared artifacts. No timing gate."""

import argparse
import os
import platform
import statistics
import sys
from importlib.metadata import version
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

from common import ROOT, read, sha, write
from compare_performance import machine

CORPUS = ROOT / "tests/fixtures/common_prompts.json"
MODELS = (
    "gpt-4o",
    "text-embedding-3-small",
    "Qwen/Qwen3-8B",
    "google/gemma-4-12B-it",
    "BAAI/bge-m3",
    "BAAI/bge-large-en-v1.5",
)


def timed(fn, repeats):
    start = perf_counter_ns()
    for _ in range(repeats):
        fn()
    return (perf_counter_ns() - start) / repeats


def compare(methods, rounds):
    """Fail on any count mismatch before reporting median latency."""
    if len(methods) != 3 or rounds < 6 or rounds % 6:
        raise ValueError("use complete sets of six permutations of three methods")
    expected = methods["tocolo"]()
    for name, fn in methods.items():
        if fn() != expected:
            raise ValueError(f"count mismatch for {name}")
    # Give fast methods enough work. Balance all six orders to share drift.
    repeats = {
        name: max(1, min(10000, round(2_000_000 / max(1, timed(fn, 2)))))
        for name, fn in methods.items()
    }
    samples = {name: [] for name in methods}
    for _ in range(rounds // 6):
        for order in permutations(methods):
            for name in order:
                samples[name].append(round(timed(methods[name], repeats[name])))
    return {
        "tokens": expected,
        "calls_per_round": repeats,
        "median_ns": {k: statistics.median(v) for k, v in samples.items()},
        "samples_ns": samples,
    }


def peers(model, pins, assets, texts):
    if model["backend"] in ("o200k_base", "cl100k_base"):
        import tiktoken

        enc = tiktoken.get_encoding(model["backend"])
        return {
            "encode_ordinary": lambda: [len(enc.encode_ordinary(t)) for t in texts],
            "encode_to_numpy": lambda: [
                len(enc.encode_to_numpy(t, disallowed_special=())) for t in texts
            ],
        }

    from tokenizers import Tokenizer

    pin = pins[model["artifact"]]
    path = assets / pin["sha256"]
    if path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
        raise ValueError(f"unverified artifact for {model['id']}")
    enc = Tokenizer.from_file(str(path))
    enc.no_padding()
    enc.no_truncation()
    return {
        "encode_batch_fast": lambda: [
            len(row) for row in enc.encode_batch_fast(texts, add_special_tokens=False)
        ],
        "encode": lambda: [len(enc.encode(t, add_special_tokens=False)) for t in texts],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verification-dir", type=Path, default=ROOT / "target/verification"
    )
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.rounds < 6 or opts.rounds % 6:
        parser.error("--rounds must be a positive multiple of 6")
    assets = opts.verification_dir / "assets"
    os.environ.update(
        TIKTOKEN_CACHE_DIR=str(opts.verification_dir / "tiktoken-cache"),
        RAYON_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )

    # A missing tiktoken cache entry would otherwise trigger a download.
    def offline(event, args):
        if event in {"socket.getaddrinfo", "socket.connect"}:
            raise RuntimeError("Run verification prepare before benchmarking")

    sys.addaudithook(offline)
    import tocolo
    from tocolo import Counter, _accelerated

    catalog = {m["id"]: m for m in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    texts = [r["text"] for r in read(CORPUS)]
    results = {}
    report = {
        "host": platform.platform(),
        "machine": machine(),
        "versions": {
            p: version(p) for p in ("tocolo-native", "tiktoken", "tokenizers", "numpy")
        },
        "threads": 1,
        "corpus_sha256": sha(CORPUS),
        "accelerator_sha256": sha(_accelerated.__file__),
        "binding_sha256": sha(tocolo.__file__),
        "runner_sha256": sha(__file__),
        "inputs": len(texts),
        "bytes": sum(len(t.encode()) for t in texts),
        "rounds": opts.rounds,
        "results": results,
    }
    for name in MODELS:
        model = catalog[name]
        with Counter(name, cache=assets, exact_text=True) as counter:
            if not counter.accelerated:
                raise RuntimeError("install the accelerated Tocolo wheel")
            methods = {"tocolo": lambda counter=counter: counter.text_batch(texts)}
            methods.update(peers(model, pins, assets, texts))
            result = compare(methods, opts.rounds)
            if model.get("artifact"):
                result["tokenizer_sha256"] = pins[model["artifact"]]["sha256"]
            medians = result["median_ns"]
            peer = min((m for m in medians if m != "tocolo"), key=medians.get)
            print(
                f"{name} {medians['tocolo'] / 1e6:.3f} ms, {peer} {medians[peer] / 1e6:.3f} ms"
            )
            results[name] = result
    write(opts.out, report)


if __name__ == "__main__":
    main()
