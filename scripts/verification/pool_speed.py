"""Measure the cost of reopening a counter for a short query on a warm host."""

import argparse
import json
import statistics
import time
from pathlib import Path

from lexcount import Counter, CounterPool


def measure(model, cache, rounds):
    query = "How many tokens? 토큰 수는?"
    samples = {key: [] for key in ("fresh", "pooled", "reused")}
    with CounterPool(cache) as pool, pool.open(model) as counter:
        expected = counter.text(query)
        for trial in range(rounds):
            for key in reversed(samples) if trial % 2 == 0 else samples:
                start = time.perf_counter_ns()
                if key == "reused":
                    result = counter.text(query)
                elif key == "pooled":
                    with pool.open(model) as temporary:
                        result = temporary.text(query)
                else:
                    with Counter(model, cache=cache) as fresh:
                        result = fresh.text(query)
                elapsed = time.perf_counter_ns() - start
                if result != expected:
                    raise ValueError(f"count changed for {model} on {key} path")
                samples[key].append(elapsed)
    return {
        "count": expected,
        "median_us": {k: statistics.median(v) / 1000 for k, v in samples.items()},
        "trials_ns": samples,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("target/verification/assets"))
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    if args.rounds < 2:
        ap.error("use at least two rounds to alternate the measurement order")
    print(
        json.dumps(
            {m: measure(m, args.cache, args.rounds) for m in args.models}, indent=2
        )
    )


if __name__ == "__main__":
    main()
