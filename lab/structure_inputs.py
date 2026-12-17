"""Generate a separate stress test for machine-generated and formatted text."""

import base64
import json
import random
import string

import field_inputs
import field_references
from v2_holdout import build

SUITE = "structured15"
BUDGETS = (64, 1024, 6144)
SHAPES = (
    "decimal",
    "float_array",
    "hex",
    "base64",
    "ids",
    "urls",
    "csv",
    "json",
    "escaped_json",
    "events",
    "math",
    "markdown",
    "emoji",
    "identifier",
    "headers",
)
SEED = 872042
REPEATS = 16


def exclude():
    yield from field_inputs.exclude()
    with (field_references.SOURCE / "texts.jsonl").open() as f:
        yield from map(json.loads, f)


def render(kind, n, rng):
    def number(bound=1000):
        return rng.randrange(bound)

    def raw(k):
        return rng.randbytes(k)

    def label():
        return "".join(rng.choices(string.ascii_lowercase, k=number(8) + 2))

    def identifier():
        z = raw(16).hex()
        return "-".join((z[:8], z[8:12], z[12:16], z[16:20], z[20:]))

    def unit():
        if kind == "float_array":
            return f"{number(20) - 10}.{number(1000000):06d}"
        if kind == "ids":
            return identifier() + "\n"
        if kind == "urls":
            return f"https://{label()}.example/v{number(10)}/{label()}/{number()}?path=%2F{label()}&id={raw(4).hex()}\n"
        if kind == "csv":
            return f'{number(1000000)},"{label()}, {label()}",{number()}.{number(100):02d},{number(2)}\r\n'
        if kind in ("json", "escaped_json"):
            data = {
                "id": number(100000),
                label(): [number(), number()],
                "ok": bool(number(2)),
            }
            if kind == "escaped_json":
                data["name"] = "".join(chr(0x4E00 + number(2048)) for _ in range(9))
            return json.dumps(data, separators=(",", ":"), ensure_ascii=True)
        if kind == "events":
            return f"2026-09-{1 + number(28):02d}T{number(24):02d}:{number(60):02d}:{number(60):02d}.{number():03d}Z INFO {label()}.{label()} status={number()} ms={number()}\n"
        if kind == "math":
            return rf"\frac{{{number()}x_{{{number(30)}}}}}{{\sqrt{{{number()}y^2+{number()}}}}} + "
        if kind == "markdown":
            return f"| {label()} | {number()} | **{label()}** | {number(100)}% |\n"
        if kind == "emoji":
            return rng.choice(
                ("🧑🏾‍💻", "🎉", "🇦🇺", "🌴", "❤️", "👩‍🚒", "🌈", "🍎", "🏋🏻‍♀️", "🏳️‍🌈")
            )
        if kind == "identifier":
            return label() + "_" + label().title() + "_" + str(number()) + "\n"
        if kind == "headers":
            return (
                f"\n{rng.choice('-=_*#~') * (12 + number(64))} {label()} {number()}\n"
            )
        raise ValueError(kind)

    if kind == "decimal":
        return "".join(rng.choices(string.digits, k=n))
    if kind == "hex":
        return raw(n // 2).hex()
    if kind == "base64":
        return base64.b64encode(raw(3 * n // 4)).decode("ascii")
    array = kind in ("float_array", "json", "escaped_json")
    parts = []
    used = 2 if array else 0
    while used < n:
        s = unit()
        used += len(s.encode()) + int(array and bool(parts))
        parts.append(s)
    return "[" + ",".join(parts) + "]" if array else "".join(parts)


def cases():
    for j, kind in enumerate(SHAPES):
        for n in BUDGETS:
            for i in range(REPEATS):
                rng = random.Random((SEED + j) * 1000000 + n * 100 + i)
                yield kind, n, render(kind, n, rng)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    build((SUITE,), (cases,), exclude)
