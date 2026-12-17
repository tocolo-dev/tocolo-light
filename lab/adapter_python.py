"""Measure count-only v2 adapters and a single-family Fast port on the same data."""

import json
import os
import struct
import sys
import time
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "target/lab/boundary/adapters"
BLOB = (DIR / "o200k.bin").read_bytes()
assert sys.byteorder == "little"
PAIR = memoryview(BLOB)[:131072].cast("h")
CTX = memoryview(BLOB)[131072:262144].cast("b")
RUN = memoryview(BLOB)[262144:262400].cast("h")
REPEAT = memoryview(BLOB)[262400:]
READ = struct.Struct("<I").unpack_from


def phase(i):
    x = ((i + 1) * 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    return (((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF) >> 16


POSITIONS = tuple((i << 16) + phase(i) for i in range(32))


def spans(n):
    if n <= 2048:
        yield 0, n
        return
    slack = (n - 2048) // 2
    for i, f in enumerate(POSITIONS):
        x = i * 64 + 2 * ((slack * f) >> 21)
        yield x - 2 * int(i != 0), x + 64


def special(b):
    n = len(b)
    a = b[0]
    if a < 128:
        digits = 48 <= a <= 57 and 48 <= b[-1] <= 57
        if not digits and (n < 2 or a != b[1] or a != b[-1]):
            return None

        def matches(s):
            return s.isdigit() if digits else s.count(a) == len(s)

        if not matches(b[:3]) or not matches(b[-3:]):
            return None
        if not all(matches(b[x:y]) for x, y in spans(n)):
            return None
        z = (RUN[48 if digits else a] * 768 + 2048) // 4096
        return max(1, min(n, (z * n + 767) // 768))
    width = 2 if a < 224 else (3 if a < 240 else 4)
    token = b[:width]
    if n != width:
        if n % width or b[width : 2 * width] != token or b[-width:] != token:
            return None
        for start, end in spans(n):
            if any(b[i] != token[i % width] for i in range(start, end)):
                return None
    cp = ord(token.decode())
    if cp >= 0x10000 and not 0x1F000 <= cp < 0x1FC00:
        return None
    index = cp - 128 - 2048 * (cp >= 0xE000) - 0xF000 * (cp >= 0x1F000)
    return min(n, max(1, (REPEAT[index] * (n // width) + 47) // 48))


def delta(x):
    return CTX[((x * 0x9E3779B9) & 0xFFFFFFFF) >> 15] * 128


def fast_bytes(b):
    """Prevalidated UTF-8 bytes only. A benchmark port, with no model resolver."""
    n = len(b)
    if not n:
        return 0
    if b[0] >= 128 or b[0] == b[-1] or 48 <= b[0] <= 57:
        special_case = special(b)
        if special_case is not None:
            return special_case
    x = (b[0] << 24) | 0xFFFFFF
    edges = PAIR[x >> 16]
    if n >= 2:
        x = (x >> 8) | (b[1] << 24)
        edges += PAIR[x >> 16] + delta(x)
    if n >= 3:
        x = (b[-1] << 24) | (b[-2] << 16) | (b[-3] << 8) | 255
    a = (x >> 8) | 0xFF000000
    y = (a >> 8) | 0xFF000000
    edges += PAIR[a >> 16] + (
        delta(a) + delta((y >> 8) | 0xFF000000) if n % 2 else delta(y)
    )
    total = 0
    for start, end in spans(n):
        for i in range(start, end - 3, 2):
            word = READ(b, i)[0]
            total += (
                PAIR[word >> 16] + CTX[((word * 0x9E3779B9) & 0xFFFFFFFF) >> 15] * 128
            )
    if n > 2048:
        value = (abs(total) * (n // 2 - 1)) // 1023
        total = value if total >= 0 else -value
    return max(1, min(n, (edges + total + 2048) >> 12))


def main():
    if os.environ.get("TOCOLO_LIGHT_LIBRARY"):
        raise RuntimeError("Unset external library override")
    sys.path.insert(0, str(DIR))
    import tocolo_light

    assert tocolo_light._accelerator is not None
    fast = tocolo_light.Estimator(sys.argv[1], "fast")
    full = tocolo_light.Estimator(sys.argv[1], "balanced")
    texts = [s for f in sys.argv[2:] for s in json.loads(Path(f).read_bytes())]
    data = [s.encode() for s in texts]
    ops = {
        "chars4": (texts, lambda s: (len(s) + 3) // 4),
        "bytes4": (data, lambda s: (len(s) + 3) // 4),
        "fast": (texts, fast.tokens),
        "balanced": (texts, full.tokens),
        "fast_bytes": (data, fast.tokens),
        "ctypes_fast": (texts, lambda s: fast._count(s)[0].tokens),
        "decode_fast": (data, lambda s: fast.tokens(s.decode())),
        "decode_length": (data, lambda s: (len(s.decode()) + 3) // 4),
        "py_fast_bytes": (data, fast_bytes),
        "py_fast_text": (texts, lambda s: fast_bytes(s.encode())),
    }
    print(len(texts), flush=True)
    for row in sys.stdin:
        name, number = row.split()
        repeats = int(number)
        if name == "verify":
            for i, (s, b) in enumerate(zip(texts, data, strict=True)):
                assert fast.tokens(s) == fast_bytes(b) == fast.tokens(b), (
                    "Fast port",
                    i,
                )
            print("true", flush=True)
            continue
        items, fn = ops[name]
        if not repeats:
            print(json.dumps(list(map(fn, items))), flush=True)
            continue
        start = time.perf_counter_ns()
        for _ in range(repeats):
            for item in items:
                fn(item)
        print(time.perf_counter_ns() - start, flush=True)


if __name__ == "__main__":
    main()
