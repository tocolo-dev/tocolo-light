"""Additional training probes, generated locally without test strings or vocabularies."""

import json
import random
import string

import number_inputs
import structure_inputs
from v2_benchmark import LAB
from v2_holdout import build

TRAIN = "machine16"
# No source or reference from the confirmation panel enters this generator.
SEED = 429080
SIZES = {
    "notation": 18000,
    "serialized": 13000,
    "estimates": 6000,
    "symbols": 6500,
    "numbers": 2500,
    "paths": 3500,
}


def exclude():
    yield from structure_inputs.exclude()
    with (LAB / structure_inputs.SUITE / "texts.jsonl").open() as stream:
        yield from map(json.loads, stream)
    for _, text in number_inputs.samples():
        yield text


def math(rng):
    # A recursive grammar makes local neighborhoods vary even with a
    # small alphabet. Every expression is a string, never evaluated.
    choose = rng.choice
    spacing = choose(("", "", " ", " ", r"\,"))
    ops = ("+", "-", "=", r"\cdot ", r"\times ", "/", r"\le ", r"\ge ", r"\pm ")
    variables = tuple("abcdeghijktuvwnrxyzABCDEFN") + (
        r"\pi",
        r"\theta",
        r"\omega",
        r"\beta",
        r"\phi",
        r"\sigma",
        r"\alpha",
    )

    def atom():
        var = choose(variables)
        num = str(rng.randrange(1, 10 ** rng.randint(1, 4)))
        return choose(
            (
                num,
                var,
                num + var,
                var + "_{" + num + "}",
                var + "^" + str(rng.randint(2, 9)),
                num + "!",
            )
        )

    def expr(depth):
        if depth == 0 or rng.randrange(8) == 0:
            return atom()
        a = expr(depth - 1)
        b = expr(depth - 1)
        op = choose(ops)
        sep = spacing + op + spacing
        return choose(
            (
                a + sep + b,
                "(" + a + sep + b + ")",
                a + sep + b,
                r"\frac{" + a + "}{" + b + "}",
                r"\dfrac{" + a + "}{" + b + "}",
                r"\sqrt{" + a + "}" + sep + b,
                r"\left(" + a + sep + b + r"\right)",
                r"\sum_{" + choose("ijnk") + "=0}^{" + a + "} " + b,
                r"\int_{" + a + "}^{" + b + "} " + atom() + r"\,dx",
                choose((r"\sin ", r"\cos ", r"\log ", r"\max ", r"\tan "))
                + a
                + sep
                + b,
                "{" + a + "}^{" + b + "}",
            )
        )

    a = expr(rng.randint(1, 3))
    b = expr(rng.randint(1, 3))
    result = choose(
        (
            "",
            "Hence ",
            "Find the value of ",
            "Given ",
            "Solve for " + choose("xyzt") + ": ",
        )
    )
    return result + choose(
        (
            "$" + a + "$",
            r"\[" + a + spacing + "=" + spacing + b + r"\]",
            a + spacing + "=" + spacing + b,
            r"\(" + a + r"\) and \(" + b + r"\)",
            a + r"\implies \boxed{" + b + "}",
            r"\begin{aligned}"
            + a
            + r" &= "
            + b
            + r" \\ &= "
            + expr(1)
            + r"\end{aligned}",
        )
    )


def word(rng):
    return "".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 14)))


def value(rng):
    v = rng.randrange(7)
    if v == 0:
        return rng.choice((True, False, None))
    if v == 1:
        start, end = rng.choice(
            (
                (0x400, 0x4FF),
                (0x4E00, 0x9F80),
                (0x3041, 0x30FF),
                (0xAC00, 0xD7A3),
                (0x1F600, 0x1F64F),
            )
        )
        return "".join(chr(rng.randint(start, end)) for _ in range(rng.randint(1, 18)))
    if v == 2:
        return [rng.randint(-1000, 1000) for _ in range(rng.randint(0, 11))]
    if v == 3:
        return rng.randrange(10 ** rng.randint(1, 11))
    if v == 4:
        return rng.randint(-100000, 100000) / rng.choice((10, 100, 10000))
    if v == 5:
        return " ".join(word(rng) for _ in range(rng.randint(1, 4)))
    return {word(rng): rng.choice((word(rng), rng.randrange(10000)))}


def serialized(rng):
    fields = (
        "items",
        "total",
        "id",
        "name",
        "type",
        "number",
        "time",
        "location",
        "options",
        "amount",
        "user",
        "result",
    )

    def record():
        return {
            rng.choice((word(rng), rng.choice(fields))): value(rng)
            for _ in range(rng.randint(1, 6))
        }

    data = (
        record() if rng.randrange(3) else [record() for _ in range(rng.randint(1, 4))]
    )
    return json.dumps(
        data,
        ensure_ascii=bool(rng.randrange(3)),
        indent=rng.choice((None, None, None, 2, 4)),
        separators=rng.choice(((",", ":"), (", ", ": "))),
    )


def estimates(rng):
    places = rng.randrange(1, 11)
    width = rng.randrange(0, 5)
    count = rng.randint(3, 24)
    values = [
        f"{rng.randrange(-(10**width), 10**width)}.{rng.randrange(10**places):0{places}d}"
        for _ in range(count)
    ]
    sep = rng.choice((",", ", ", "; ", "|", "\t", "\n", " "))
    pair = rng.choice(("[]", "()", "{}", "  "))
    return pair[0] + sep.join(values) + pair[1]


def symbol(rng):
    skin = rng.choice(("", *(chr(i) for i in range(0x1F3FB, 0x1F400))))
    if rng.randrange(5) == 0:
        return "".join(chr(rng.randrange(0x1F1E6, 0x1F200)) for _ in range(2))
    if rng.randrange(4) == 0:
        return chr(rng.randrange(0x2600, 0x27C0)) + "\ufe0f"
    if rng.randrange(2):
        person = rng.choice(
            (
                "👩",
                "👨",
                "🧑",
                "🧔",
                "🧒",
                "🚴",
                "🙋",
                "🤸",
                "🧗",
                "👷",
                "👮",
                "🧍",
                "🧎",
                "👋",
            )
        )
        extra = rng.choice(
            (
                "",
                "",
                "\u200d⚕️",
                "\u200d🔬",
                "\u200d🚀",
                "\u200d🎓",
                "\u200d🍳",
                "\u200d🎨",
                "\u200d♀️",
                "\u200d♂️",
            )
        )
        return person + skin + extra
    a, b = rng.choice(
        ((0x1F300, 0x1F5FF), (0x1F600, 0x1F64F), (0x1F680, 0x1F6C5), (0x1F910, 0x1F9FF))
    )
    return chr(rng.randint(a, b))


def symbols(rng):
    # Some generated combinations are deliberately raw scalar sequences
    # and do not have an assigned glyph.
    sep = rng.choice(("", "", "", " ", " | ", "\n"))
    return sep.join(symbol(rng) for _ in range(rng.randint(2, 16)))


def numbers(rng):
    digits = rng.sample(string.digits, rng.randrange(2, 11))
    n = rng.randrange(5, 196)
    return "".join(rng.choices(digits, k=n))


def paths(rng):
    sep = rng.choice(("/", ".", "::", "-", "_", "%2F"))
    full = sep.join(word(rng) for _ in range(rng.randint(2, 7)))
    prefix = rng.choice(("", "/tmp/", "GET /", "https://example.org/", "app."))
    args = "&".join(
        word(rng) + "=" + rng.choice((str(rng.randrange(1000000)), word(rng)))
        for _ in range(rng.randrange(4))
    )
    return prefix + full + ("?" + args if args else "")


GENERATORS = {
    "notation": math,
    "serialized": serialized,
    "estimates": estimates,
    "numbers": numbers,
    "paths": paths,
    "symbols": symbols,
}


def cases():
    for j, (name, n) in enumerate(SIZES.items()):
        rng = random.Random(SEED + j)
        for _ in range(n):
            yield "machine", name, GENERATORS[name](rng)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    build((TRAIN,), (cases,), exclude)
