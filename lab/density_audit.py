"""Recompute edges, sample offsets, residuals and extrapolation independently."""

import functools
import json
import random
import tempfile
from pathlib import Path

from boundary_labels import OUT
from density_benchmark import DIR, EXACT, EXE, SAMPLES, VECTOR, light, table
from energy import worker
from profiles import PROFILES


@functools.cache
def phase(j):
    k = ((j + 1) * 0x9E3779B9) % (1 << 32)
    k = ((k ^ (k >> 16)) * 0x7FEB352D) % (1 << 32)
    return (((k ^ (k >> 15)) * 0x846CA68B) % (1 << 32)) >> 16


def spans(pairs, cap, width):
    """Indices of the central bytes only, in original string coordinates."""
    take = cap // 2
    assert pairs > take
    count = cap // width
    return [
        2 + width * j + 2 * ((pairs - take) * (65536 * j + phase(j)) // (65536 * count))
        for j in range(count)
    ]


def div(x, n):
    return abs(x) // n if x >= 0 else -(abs(x) // n)


def counts(text, fixed, prices):
    b = text.encode()
    n = len(b)
    assert not b[0:1].isdigit() and not b.startswith(b[:1] * 2)
    assert len(text) < 2 or text[:1] != text[1:2]
    if not n > 516:
        return {}
    pairs = (n - 3) // 2

    def local(center):
        word = int.from_bytes(
            (b[center - 1 : center + 3] if center else b"\xff" + b[:3]).ljust(
                4, b"\xff"
            ),
            "little",
        )
        cost = fixed[word & 0xFFFFFF] - 64
        bucket = (word * 0x9E3779B9 % (1 << 32)) >> 12
        delta = fixed[(1 << 24) + bucket]
        return 64 * (cost + 2 * (delta if delta < 128 else delta - 256))

    def approx(k):
        hi = b[k] >> 4
        if b[k] == b[k - 1]:
            return prices[32 + hi]
        return prices[hi] + prices[16 + (b[k] & 15)]

    def rounded(z):
        return min(n, max(1, (z + 2048) // 4096))

    @functools.cache
    def broad(limit):
        if pairs <= limit // 2:
            size = pairs // 8 * 16
            total = sum(approx(k) for k in range(2, 2 + size))
        else:
            size = limit
            total = sum(
                approx(k) for j in spans(pairs, limit, 64) for k in range(j, j + 64)
            )
        return div(64 * total * pairs, size // 2)

    edges = local(0) + local(n - 2 if n % 2 == 0 else n - 1)
    out = {}
    for cap in (512, 1024, 2048):
        if cap // 2 >= pairs:
            continue
        start = spans(pairs, cap, 16)
        detail = sum(local(j + k) for j in start for k in range(0, 16, 2))
        low = sum(approx(j + k) for j in start for k in range(16))
        delta = div((detail - 64 * low) * pairs, cap // 2)
        out[f"narrow{cap}"] = rounded(edges + div(detail * pairs, cap // 2))
        if cap == 512:
            out["coarse"] = rounded(edges + broad(2048))
            out["scalar512"] = out["vector512"] = rounded(edges + delta + broad(2048))
            out["vector512x8"] = rounded(edges + delta + broad(4096))
        else:
            out[f"vector{cap}"] = rounded(edges + delta + broad(4096))
    return out


def examples():
    rng = random.Random(99812)
    for cap in (512, 1024, 2048, 4096):
        for size in [cap + j for j in range(-5, 22)] + [cap * 7 + 7, cap * 65 + 29]:
            body = (
                "a "
                + rng.choice(
                    ["🌲abc,字", "右∑️", "++++\n\n79", "t    x", "Дə!号🌎", "0301e-4"]
                )
                * size
            )
            b = body.encode()[:size].decode(errors="ignore")
            yield b + "?" * (size - len(b.encode()))
    for text in (
        "丙丁",
        "ث。☺️🎐2 ",
        "🐔crème\t123",
        "ab我々",
        "Q\0!∫🌱",
        "¿£~=中文. ",
        "ß大31",
        "a\n",
    ):
        yield text * 2351


def run():
    texts = list(examples())
    specials = [
        "",
        "é",
        "9" * 17099,
        "AB" * 7001,
        "中" * 4000,
        "Я" * 303,
        "0" * 1097,
        "03" * 4099,
    ]
    with tempfile.TemporaryDirectory(dir=DIR) as temp:
        path = Path(temp) / "edges.json"
        path.write_text(json.dumps(texts + specials), encoding="utf-8")
        for i in EXACT:
            family = PROFILES[i][0]
            data = (OUT / f"machine-corrected-{family}.bin").read_bytes()
            rates = memoryview(table(i).read_bytes()).cast("b")
            paired = memoryview(table(i, "paired").read_bytes()).cast("b")
            hi = table(i, "high").read_bytes()
            high = memoryview(hi + bytes(16) + hi).cast("b")
            with worker(EXE, [path], light(i)) as (_, size, cmd):
                assert size == len(texts) + len(specials)
                assert cmd("verify", 0)
                got = {k: cmd(k, 0) for k in (*SAMPLES, *VECTOR)}
                for row, s in enumerate(texts):
                    expected = counts(s, data, rates)
                    for key, prices, small in (
                        ("paired", paired, "vector512"),
                        ("high", high, "vector512x8"),
                    ):
                        new = counts(s, data, prices)
                        if small in new:
                            expected[key + "512"] = new[small]
                            if key == "paired":
                                expected["paired512x8"] = new["vector512x8"]
                        if "vector1024" in new:
                            expected[key + "1024"] = new["vector1024"]
                    for k, v in expected.items():
                        assert got[k][row] == v, (family, row, k, got[k][row], v)
    print(
        len(texts),
        "synthetic strings and",
        len(specials),
        "special cases across",
        len(EXACT),
        "families",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    run()
