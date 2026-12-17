"""Structured calibration probes generated independently of benchmark templates."""

import hashlib
import json
import os
import random
import string
import subprocess

from profiles import PROFILES, ROOT
from reference import oracle
from v2_benchmark import INITIAL, STRUCTURED
from v2_data import OUT, fragments, normalize, overlaps, protect

OUTPUT = OUT / "formats"


def numbers(rng):
    for _ in range(17000):
        width = rng.choice([1, 2, 3, 4, 5, 6, 8, 10])
        places = rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10])
        delimiter = rng.choice(
            [",", ",", ", ", ", ", ";", "/", "  ", "\t", "|", " ", " \t", " | ", "\n"]
        )
        q = rng.choice(["", "", "", "", '"'])
        sign = rng.choice(["", "", "+-", "-"])
        n = rng.choice([1, 2, 3, 5, 6, 8, 9, 14, 19])
        cells = []
        for _ in range(n):
            num = str(rng.randrange(10**width))
            if sign and rng.random() < 0.5:
                num = rng.choice(sign) + num
            if places:
                num += "." + "".join(rng.choices(string.digits, k=places))
            cells.append(q + num + q)
        text = delimiter.join(cells)
        if rng.random() < 0.2:
            text = (
                rng.choice(["[", "x: ", "| ", "v = ", " "])
                + text
                + rng.choice(["]", " |", "\n", ";", ""])
            )
        yield "decimals", text


def records(rng):
    # Duplicate entries in this list give common field names more weight.
    vocabulary = """
    read write send receive open close run get post update email book time
    when now in index endpoint alpha beta header proxy main this string
    special params title color style section chapter first last price steps
    article next name age point record address new contact key state value
    model unit session reason region token message include skip size create
    order optional status owner example items location team member warning
    timeout secure environment page script sort dynamic default response
    endpoint kind type class table path rule control label actions call
    execute arguments function result input output record count text name id
    time name width height modal type description language created devices
    channel foo bar search file resource data body number since cursor company
    cloud distance request return lazy return nested task summary title memo
    line
    """
    words = vocabulary.split()

    def key():
        n = rng.choice([1, 1, 1, 1, 2, 2, 3])
        return rng.choice(["_", "-", " ", "", "."]).join(rng.choices(words, k=n))

    def atom():
        k = rng.randrange(10)
        if k <= 3:
            return " ".join(rng.choices(words, k=rng.randrange(1, 10)))
        if k == 4:
            return key() + "_" + rng.randbytes(rng.choice([4, 8, 20])).hex()
        if k == 5:
            return rng.choice([True, False, None])
        if k == 6:
            return round(rng.uniform(-40, 40), rng.randrange(1, 8))
        if k == 7:
            return rng.choices(words, k=rng.randint(1, 6))
        return rng.randrange(10 ** rng.randrange(1, 10))

    def dump(x):
        return json.dumps(
            x,
            separators=rng.choice([(",", ":"), (",", ":"), (", ", ": "), (", ", ": ")]),
            ensure_ascii=False,
        )

    for i in range(18500):
        d = {key(): atom() for _ in range(rng.randint(1, 5))}
        t = dump(d)
        if i % 4 == 0:
            yield (
                "fields",
                rng.choice([t, json.dumps(d, indent=2), json.dumps(d, indent=4)]),
            )
        elif i % 4 == 1:
            yield "escapes", dump(t)
        else:
            nested = {key(): atom(), key(): t}
            if (i % 3) == 0:
                nested = {key(): key(), key(): nested}
            yield "escapes", dump(nested)


def generate():
    rng = random.Random(129955)
    yield from numbers(rng)
    yield from records(rng)


def forbidden():
    yield from protect()
    for name in INITIAL:
        with (OUT / name / "texts.jsonl").open() as f:
            yield from map(json.loads, f)
    for name in STRUCTURED:
        yield from json.loads((OUT / "sizes" / f"{name}.json").read_bytes())


def build():
    OUTPUT.mkdir(exist_ok=True)
    seen = set()
    blocked = set()
    for s in forbidden():
        seen.add(normalize(s))
        blocked.update(fragments(s))
    with (OUT / "fit/texts.jsonl").open() as fit:
        seen.update(normalize(t) for t in map(json.loads, fit))
    groups = []
    with (OUTPUT / "texts.jsonl").open("w") as f:
        for kind, text in generate():
            s = normalize(text)
            if not s or s in seen or overlaps(s, blocked):
                continue
            seen.add(s)
            groups.append(kind)
            print(json.dumps(text), file=f)
    (OUTPUT / "groups.json").write_text(json.dumps(groups))
    print(len(groups), "new probes", flush=True)
    with (
        (OUTPUT / "texts.jsonl").open("rb") as f,
        (OUTPUT / "labels.tsv").open("wb") as labels,
        (OUTPUT / "methods.tsv").open("wb") as log,
    ):
        subprocess.run(
            oracle(),
            stdin=f,
            stdout=labels,
            stderr=log,
            check=True,
            env=dict(os.environ, LIGHT_ASSETS=str(ROOT / "target/assets")),
        )
    if (OUTPUT / "methods.tsv").read_bytes() != (OUT / "fit/methods.tsv").read_bytes():
        raise ValueError("reference profiles changed")
    with (OUTPUT / "labels.tsv").open() as f:
        assert sum(len(line.split()) == len(PROFILES) for line in f) == len(groups)
    for file in sorted(OUTPUT.iterdir()):
        print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
