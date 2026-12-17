"""Measure the private compiled extension on the same strings as the Rust preview."""

import json
import os
import sys
import time
from pathlib import Path


def main():
    if os.environ.get("TOCOLO_LIGHT_LIBRARY"):
        raise RuntimeError("Unset external library override")
    root = Path(__file__).resolve().parents[1] / "target/lab/boundary/bridge"
    sys.path.insert(0, str(root))
    import tocolo_light_preview as kit

    assert kit._accelerator is not None and kit.families() == ("o200k",)
    fast = kit.Estimator(sys.argv[1], "fast")
    balanced = kit.Estimator(sys.argv[1])
    texts = [
        s for source in sys.argv[2:] for s in json.loads(Path(source).read_bytes())
    ]
    raw = [s.encode() for s in texts]
    methods = {
        "chars4": (texts, lambda s: (len(s) + 3) // 4),
        "bytes4": (raw, lambda b: (len(b) + 3) // 4),
        "fast": (texts, fast.tokens),
        "balanced": (texts, balanced.tokens),
        "fast_bytes": (raw, fast.tokens),
        "balanced_bytes": (raw, balanced.tokens),
        "decode_fast": (raw, lambda b: fast.tokens(b.decode())),
        "decode_length": (raw, lambda b: (len(b.decode()) + 3) // 4),
        "details_fast": (texts, lambda s: fast.estimate(s).tokens),
        "ctypes_fast": (texts, lambda s: fast._count(s)[0].tokens),
    }
    print(len(texts), flush=True)
    for line in sys.stdin:
        name, n = line.split()
        if name == "verify":
            for invalid in (
                lambda: kit.Estimator("not-a-model"),
                lambda: kit.Estimator("gpt-4"),
                lambda: kit.Estimator("o200k", "tiny"),
                lambda: fast.tokens(b"0" * 8192 + b"\xff"),
                lambda: fast.tokens("invalid\ud800"),
            ):
                try:
                    invalid()
                except ValueError:
                    continue
                raise AssertionError("Invalid input was accepted")
            for model in (fast, balanced):
                for s, b in zip(texts, raw, strict=True):
                    a, z = model.estimate(s), model.estimate(b)
                    assert a == z and a.tokens == model.tokens(s) == model.tokens(b)
                    assert a.total_bytes == len(b) and a.family == "o200k"
                    assert a.quality == "estimate" and a.mode == model.mode
                    assert a.method == (
                        "light-preview-six"
                        if model is balanced
                        else "light-preview-corrected"
                    )
                    cap = (
                        2048
                        if model is fast
                        else 4096
                        if len(b) < 32768
                        else 8192
                        if len(b) < 131072
                        else 16384
                    )
                    assert a.sampled_bytes == min(len(b), cap)
            print("true", flush=True)
            continue
        items, run = methods[name]
        if int(n) == 0:
            print(json.dumps(list(map(run, items))), flush=True)
            continue
        begin = time.perf_counter_ns()
        for _ in range(int(n)):
            for item in items:
                run(item)
        print(time.perf_counter_ns() - begin, flush=True)


if __name__ == "__main__":
    main()
