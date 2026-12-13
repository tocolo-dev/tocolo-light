"""Record local baselines with explicit units. Timing drift is advisory."""

import platform
import resource
import statistics
import time

from common import ROOT, check_benchmark_method, read, require
from tocolo import Counter


def median_ns(fn, loops=1):
    values = []
    for _ in range(7):
        start = time.perf_counter_ns()
        for _ in range(loops):
            fn()
        values.append((time.perf_counter_ns() - start) // loops)
    return int(statistics.median(values))


def run(cache):
    models = {row["id"]: row for row in read(ROOT / "data/models.json")}
    pins = read(ROOT / "data/artifacts.json")
    rows = {}
    long = "English Ελληνικά 日本語 👨🏽‍💻 print(123)\n" * 3000
    for model in (
        "gpt-4o",
        "BAAI/bge-large-en-v1.5",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen4-35B-A3B",
        "claude-opus-5-5",
    ):
        strict = model != "claude-opus-5-5"

        def open_and_count():
            with Counter(model, cache=str(cache), exact_text=strict) as c:
                require(c.text("hi")["tokens"] > 0, "invalid benchmark output")

        cold = median_ns(open_and_count)
        with Counter(model, cache=str(cache), exact_text=strict) as c:
            short = "hello κόσμε"
            result = c.text(long)
            if repo := models[model].get("artifact"):
                check_benchmark_method(model, result["method"], pins[repo]["sha256"])
            fits = result["tokens"]
            rows[model] = {
                "method": result["method"],
                "new_handle_first_count_ns": cold,
                "warm_scalar_ns": median_ns(lambda: c.text(short), 500),
                "warm_batch_256_ns": median_ns(lambda: c.text_batch([short] * 256), 20),
                "long_count_ns": median_ns(lambda: c.text(long)),
                "long_truncate_at_exact_budget_ns": median_ns(
                    lambda: c.truncate(long, fits)
                ),
                "long_utf8_bytes": len(long.encode()),
                "long_tokens": fits,
            }
    # Time early exits separately so a whole-input normalization fallback is visible.
    prefix = {}
    for label, model, text in [
        ("late_unicode", "Qwen/Qwen3.8-27B", "hello world " * 50000 + "é"),
        ("nfc", "Qwen/Qwen3.8-27B", "café " * 100000),
        ("ranked", "Qwen/Qwen4-35B-A3B", "hello world " * 50000),
    ]:
        with Counter(model, cache=str(cache)) as c:
            require(
                c.text("hi")["method"] == rows[model]["method"],
                f"benchmark method changed for {model}",
            )
            require(not c.fits(text, 3), "expected a budget overflow")
            prefix[label] = {
                "model": model,
                "utf8_bytes": len(text.encode()),
                "fits_budget_3_ns": median_ns(lambda: c.fits(text, 3), 20),
            }
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "host": platform.platform(),
        "processor": platform.machine(),
        "median_trials": 7,
        "rows": rows,
        "prefix_checks": prefix,
        "process_peak_rss_bytes": peak
        if platform.system() == "Darwin"
        else peak * 1024,
        "verified_cache_bytes": sum(
            p.stat().st_size for p in cache.iterdir() if len(p.name) == 64
        ),
        "scope": "warm filesystem cache; new handle includes construction, shared bundled tables may be warm",
    }
