"""Compare Tocolo 2.1.0 and Light on identical in-memory strings, offline."""

import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import zipfile
from contextlib import contextmanager

from profiles import BASE, PROFILES, REF, ROOT

LAB = ROOT / "target/lab"
OUT = LAB / "cost"
MODES = ("tiny", "fast", "balanced", "full")
SIZES = (16, 128, 256, 1024, 4096)
TRIALS = 11
BUDGET = {"window_bytes": 64, "min_strata": 16, "max_strata": 16}


def read(name):
    fingerprints = json.loads((ROOT / "docs/datasets.json").read_bytes())
    if fingerprints["tocolo"] != BASE:
        raise ValueError("Wrong reference")
    expected = fingerprints["corpora"][name]
    raw = (LAB / name / "texts.jsonl").read_bytes()
    labels = (LAB / name / "labels.tsv").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != expected["texts"]
        or hashlib.sha256(labels).hexdigest() != expected["counts"]
    ):
        raise ValueError(f"Different inputs for {name}")
    return [json.loads(line) for line in raw.splitlines()], [
        tuple(map(int, line.split())) for line in labels.splitlines()
    ]


def datasets():
    english, labels = read("english")
    yield "english", english, [row[0] for row in labels]
    mixed, labels = read("external")
    yield "multilingual", mixed, [row[0] for row in labels]
    # Use complete nonoverlapping blocks of the same byte stream within
    # each size. Only a partial scalar at either edge can be discarded.
    raw = "\n\n".join(english).encode()
    for kib in SIZES:
        size = kib * 1024
        blocks = [
            raw[i : i + size].decode("utf-8", "ignore")
            for i in range(0, len(raw) - size + 1, size)
        ]
        yield f"{kib}KiB", blocks, None
    technical, labels = read("long")
    yield "long", technical, [row[0] for row in labels]
    rows = tokenx_fixtures()
    for part in ("samples", "holdout"):
        subset = [r for r in rows if r[0] == part]
        yield f"tokenx-{part}", [r[2] for r in subset], [r[3] for r in subset]


def tokenx_fixtures():
    # Tagged upstream fixtures, as assembled by lab/tokenx.py.
    raw = (LAB / "tokenx/data.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (
        "7c4d4e53488b24fe2e6ee200b032eb9a7a4f6d082c899f9143772dd7079d4938"
    ):
        raise ValueError("Different TokenX fixture set")
    return json.loads(raw)


def measure(docs, operations):
    # Equal loop and sum overhead. The length rule is inlined, as in
    # lab/python_speed.py. All other functions are bound before timing.
    def run(f, rounds):
        start_cpu = time.process_time_ns()
        start = time.perf_counter_ns()
        for _ in range(rounds):
            if f is None:
                total = sum((len(t) + 3) // 4 for t in docs)
            else:
                total = sum(f(t) for t in docs)
        wall = time.perf_counter_ns() - start
        cpu = time.process_time_ns() - start_cpu
        assert total > 0
        return wall, cpu

    repeats = {}
    for key, fn in operations.items():
        loops = 1
        while run(fn, loops)[0] < 3_000_000:
            loops *= 2
        repeats[key] = loops
        run(fn, loops)
    keys = list(operations)
    rows = {k: [] for k in keys}
    for trial in range(TRIALS):
        # Rotate the order so thermal or background load affects every method.
        start = trial % len(keys)
        for k in keys[start:] + keys[:start]:
            n = repeats[k]
            wall, cpu = run(operations[k], n)
            rows[k].append((wall / (n * len(docs)), cpu / (n * len(docs))))
    return {
        key: {
            "wall_ns": round(statistics.median(w), 2),
            "cpu_ns": round(statistics.median(c), 2),
            "p90_ns": round(sorted(w)[9], 2),
            "passes_per_trial": repeats[key],
        }
        for key, values in rows.items()
        for w, c in [zip(*values, strict=True)]
    }


def wape(pred, ref):
    return sum(abs(a - b) for a, b in zip(pred, ref, strict=True)) / sum(ref)


def compare(docs, labels, regular, light, tiktoken):
    expected = [regular.text_tokens(t) for t in docs]
    if labels is not None and expected != labels:
        raise ValueError("Tocolo and saved labels differ")
    if expected != [len(tiktoken.encode_ordinary(t)) for t in docs]:
        raise ValueError("Tocolo and tiktoken disagree")
    total = sum(len(t.encode()) for t in docs)
    estimators = {m: light.Estimator("gpt-4o", m) for m in MODES}
    functions = {
        "chars4": None,
        **{m: e.tokens for m, e in estimators.items()},
        "balanced_details": lambda t: estimators["balanced"].estimate(t).tokens,
        "regular": regular.text_tokens,
        "sampled": lambda t: regular.estimate_sampled(t)["tokens"],
        "sampled1024": lambda t: regular.estimate_sampled(t, **BUDGET)["tokens"],
        "tiktoken": lambda t: len(tiktoken.encode_ordinary(t)),
    }
    result = {
        "texts": len(docs),
        "bytes": total,
        "tokens": sum(expected),
        "methods": {},
    }
    meta = result["methods"]
    for key, opts in [("sampled", {}), ("sampled1024", BUDGET)]:
        counted = [regular.estimate_sampled(t, **opts) for t in docs]
        for n, sample, t in zip(expected, counted, docs, strict=True):
            fallback = sample["exact_fallback"]
            if fallback:
                assert sample["tokens"] == n and sample["quality"] == "exact"
            else:
                assert sample["quality"] == "estimate" and sample["strata"] > 0
            assert sample["total_bytes"] == len(t.encode())
            if key == "sampled":
                assert fallback == (sample["total_bytes"] <= 131075)
        meta[key] = {
            "fallbacks": sum(v["exact_fallback"] for v in counted),
            "scored_bytes": sum(v["sampled_bytes"] for v in counted),
            "wape": wape([v["tokens"] for v in counted], expected),
        }
    for mode, est in estimators.items():
        results = [est.estimate(t) for t in docs]
        meta[mode] = {
            "scored_bytes": sum(v.sampled_bytes for v in results),
            "wape": wape([v.tokens for v in results], expected),
        }
    meta["balanced_details"] = dict(meta["balanced"])
    meta["chars4"] = {"wape": wape([(len(t) + 3) // 4 for t in docs], expected)}
    meta["regular"] = {"scored_bytes": total, "wape": 0}
    meta["tiktoken"] = {"wape": 0}
    timings = measure(docs, functions)
    for key, timing in timings.items():
        meta[key].update(timing)
    return result


def model_estimates(tocolo, light):
    # Keep Qwen's artifacts present and absent in separate explicit calls.
    docs, labels = read("english")
    data = {}
    for name, cached in [
        ("qwen3", True),
        ("qwen3", False),
        ("claude-legacy", False),
        ("claude-modern", False),
        ("gemma3", True),
    ]:
        i = [p[0] for p in PROFILES].index(name)
        family, model, quality = PROFILES[i]
        proxy = family == "qwen3" and not cached
        key = "qwen3-proxy" if proxy else family
        with tocolo.Counter(
            model, cache=str(ROOT / "target/assets") if cached else None
        ) as counter:
            info = counter.text("hello world")
            expected = [row[i] for row in labels]
            counts = [counter.text_tokens(s) for s in docs]
            assert counter.accelerated
            if proxy:
                assert info["method"] == "o200k_base_proxy_missing_asset"
                assert counts == [r[0] for r in labels]
            else:
                assert info["quality"] == quality and counts == expected
            balanced = light.Estimator(model)
            data[key] = {
                "model": model,
                "method": info["method"],
                "quality": info["quality"],
                "tocolo_difference": wape(counts, expected),
                "light_difference": wape([balanced.tokens(t) for t in docs], expected),
                "timings": measure(
                    docs, {"tocolo": counter.text_tokens, "balanced": balanced.tokens}
                ),
            }
            print(key, data[key], flush=True)
    return data


def benchmark():
    import tiktoken
    import tocolo
    import tocolo_light as light

    assert light._accelerator is not None
    enc = tiktoken.get_encoding("o200k_base")
    output = {
        "tocolo_base": BASE,
        "light": light.__version__,
        "python": platform.python_version(),
        "tiktoken": tiktoken.__version__,
        "platform": platform.platform(),
        "rayon_threads": os.getenv("RAYON_NUM_THREADS", "default"),
        "sets": {},
    }
    with tocolo.Counter("gpt-4o") as counter:
        assert counter.accelerated and counter.text("ok")["method"] == "o200k_base"
        for n in (131075, 131076):
            assert counter.estimate_sampled("abcd" * (n // 4) + "x" * (n % 4))[
                "exact_fallback"
            ] == (n == 131075)
        for name, docs, labels in datasets():
            row = compare(docs, labels, counter, light, enc)
            output["sets"][name] = row
            print(
                name,
                row["texts"],
                {k: v["wall_ns"] for k, v in row["methods"].items()},
                "fallbacks",
                row["methods"]["sampled"]["fallbacks"],
                flush=True,
            )
    output["profiles"] = model_estimates(tocolo, light)
    return output


@contextmanager
def local_wheels():
    """Use local wheels with default thread counts."""
    if not __debug__:
        raise RuntimeError("The comparisons require Python assertions")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        for folder, pattern in [
            (REF / "dist", "tocolo-2.1.0-cp310-abi3-*.whl"),
            (ROOT / "dist", "tocolo_light-*-cp310-abi3-*.whl"),
        ]:
            (wheel,) = folder.glob(pattern)
            with zipfile.ZipFile(wheel) as z:
                z.extractall(directory)
        for k in (
            "TOCOLO_LIBRARY",
            "LEXCOUNT_LIBRARY",
            "TOCOLO_LIGHT_LIBRARY",
            "TOCOLO_ACCELERATOR",
            "LEXCOUNT_ACCELERATOR",
            "RAYON_NUM_THREADS",
        ):
            os.environ.pop(k, None)
        sys.path.insert(0, directory)
        try:
            yield
        finally:
            sys.path.remove(directory)


if __name__ == "__main__":
    with local_wheels():
        output = benchmark()
        (OUT / "python.json").write_text(json.dumps(output, indent=2) + "\n")
