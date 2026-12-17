"""Time existing Python estimator packages on the application holdout."""

import json
import sys
import time
from functools import partial
from pathlib import Path


def main():
    folder = Path(sys.argv[1])
    sys.path[:0] = [str(folder / "calibrator/python/src"), str(folder / "tocount-0.5")]
    from tocount import TextEstimator, estimate_text_tokens
    from token_calibrator import TokenEstimator

    assert sys.argv[2] == "o200k"
    texts = json.loads(Path(sys.argv[3]).read_bytes())
    stock = TokenEstimator()
    preset = TextEstimator.TIKTOKEN_O200K
    methods = {
        "chars4": lambda t: (len(t) + 3) // 4,
        "tocount_english": partial(
            estimate_text_tokens, estimator=preset.LINEAR_ENGLISH
        ),
        "tocount_all": partial(estimate_text_tokens, estimator=preset.LINEAR_ALL),
        "tocount_default": estimate_text_tokens,
        "zlogic": partial(stock.estimate, "gpt-4o"),
    }
    print(len(texts), flush=True)
    for line in sys.stdin:
        op, n = line.split()
        repeats = int(n)
        if op == "verify":
            print("true", flush=True)
            continue
        method = methods[op]
        if not repeats:
            print(json.dumps(list(map(method, texts))), flush=True)
            continue
        start = time.perf_counter_ns()
        for _ in range(repeats):
            for s in texts:
                method(s)
        print(time.perf_counter_ns() - start, flush=True)


if __name__ == "__main__":
    main()
