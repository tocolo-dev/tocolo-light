"""Measure one first count in a fresh interpreter for compare_performance.py."""

import json
import resource
import sys
import time

from lexcount import Counter


def peak():
    # Darwin reports bytes and Linux reports KiB. Includes interpreter and loader.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


if __name__ == "__main__":
    library, cache, model = sys.argv[1:]
    baseline = peak()
    started = time.perf_counter_ns()
    with Counter(model, library=library, cache=cache) as counter:
        loaded = time.perf_counter_ns()
        answer = counter.text("How many tokens? 토큰 수는?")
        end = time.perf_counter_ns()
        print(
            json.dumps(
                {
                    "count": answer,
                    "open_ns": loaded - started,
                    "first_text_ns": end - loaded,
                    "initial_peak_rss_bytes": baseline,
                    "peak_rss_bytes": peak(),
                }
            )
        )
