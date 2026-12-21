"""Generated structural training rows with no change to the scorer or pack size."""

import argparse
import json
import keyword
import os
import string
import struct
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from urllib.parse import quote

import compare
import family_fit
import family_labels
import medium_cases
import numpy as np
import pair_check
import passage_fit
import shape_cases
import tail_fit
from adapt_inputs import fingerprint, read
from build import digest, put, verify_export
from labels import EXACT, oracle
from residual_cases import pin
from traces import HERE, ROOT

WORK = ROOT / "shapes"
INPUT = HERE / "shape_inputs.json"
GOLD = HERE / "shape_labels.json"
PINS = HERE / "shape_fits.json"
TEXT = WORK / "training.json"
EXE = WORK / "fit"
GROUPS = ("symbol", "keyword", "format")
KEYS = (
    *(f"all{k}" for k in [0, 1, 4, 16, 64, 256, 1024, 4096]),
    *(f"{g}{k}" for g, k in product(GROUPS, (64, 1024))),
)


def tile(s):
    return s * ((1024 + len(s.encode()) - 1) // len(s.encode()))


def symbols():
    for c, repeats, gap in product(
        string.punctuation + string.whitespace,
        (1, 2, 3, 4, 8, 16, 32, 64),
        (0, 1, 2, 4, 8, 16, 32, 64),
    ):
        for t in (" " * gap + c * repeats, c * repeats + " " * gap):
            yield tile(t)
            if not c.isprintable() or c in '"\\':
                yield tile(json.dumps(t)[1:-1])


def words():
    keywords = set(keyword.kwlist + keyword.softkwlist)
    keywords.update(
        [
            "async",
            "await",
            "break",
            "case",
            "catch",
            "class",
            "const",
            "def",
            "do",
            "else",
            "enum",
            "export",
            "fn",
            "for",
            "from",
            "function",
            "if",
            "impl",
            "in",
            "interface",
            "let",
            "match",
            "mod",
            "move",
            "mut",
            "new",
            "not",
            "or",
            "pub",
            "ref",
            "return",
            "self",
            "static",
            "struct",
            "super",
            "switch",
            "then",
            "throw",
            "type",
            "use",
            "var",
            "where",
            "while",
            "with",
            "yield",
        ]
    )
    keywords.update(
        [
            "SELECT",
            "FROM",
            "LEFT",
            "JOIN",
            "WHERE",
            "GROUP",
            "BY",
            "HAVING",
            "ORDER",
            "BY",
            "NOT",
            "NULL",
            "AND",
            "OR",
            "LIKE",
            "IN",
            "AS",
            "ON",
            "LIMIT",
        ]
    )
    for word, prefix, cycle, join in product(
        sorted(keywords),
        ("", "x", "id", "_", "N"),
        (2, 10, 100, 257),
        (" ", "\n", ", "),
    ):
        yield tile(join.join(f"{word} {prefix}{j}" for j in range(cycle)) + join)


def formats():
    for pad, base, sep in product(
        (0, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96),
        (2, 8, 10, 16),
        (" ", ", ", "\n", " | "),
    ):
        spec = {2: "b", 8: "o", 10: "d", 16: "x"}[base]
        v = sep.join(format(j, spec).rjust(pad) for j in range(96)) + sep
        yield tile(v)
        yield tile(json.dumps(v)[1:-1])
    for width, pattern, sep in product(
        (8, 16, 32, 64), ("x{:02x}", "x{:02X}", "{:03o}", "u{:04x}"), ("", " ", "\n")
    ):
        t = sep.join("\\" + pattern.format((j * 137) % 256) for j in range(256))
        for depth in range(2):
            if depth:
                t = json.dumps(t)[1:-1]
            yield tile(
                "\n".join(t[j : j + width].ljust(96) for j in range(0, len(t), width))
            )
    for first in (
        0x41,
        0xC0,
        0x391,
        0x410,
        0x620,
        0x905,
        0x3041,
        0x4E00,
        0xAC00,
        0x1F600,
    ):
        for width, sep in product((1, 2, 3, 5, 8, 16, 32), (" ", "/", "-", "&")):
            s = sep.join(
                "".join(chr(first + (i + 3 * j) % 26) for j in range(width))
                for i in range(40)
            )
            yield tile(quote(s, safe=""))
            yield tile(quote(s, safe="").lower())
            yield tile(json.dumps(s, ensure_ascii=True)[1:-1])
    for glyph, span in product(" .+#=-|*█░▒▓▀▄■□─│", (1, 2, 4, 8, 16, 32)):
        s = "".join(f"\x1b[{30 + j % 8}m" + glyph * span + "\x1b[0m" for j in range(32))
        for _ in range(3):
            yield tile(s)
            s = json.dumps(s, ensure_ascii=False)[1:-1]


def meta():
    return {
        "plan": digest(shape_cases.PLAN),
        "reserved": digest(shape_cases.META),
        "base": digest(passage_fit.INPUTS),
        "text": digest(TEXT),
        "binary": {g: digest(WORK / (g + ".bin")) for g in GROUPS},
    }


def prepare():
    blocked = passage_fit.exclusions()
    blocked.update(map(fingerprint, read(passage_fit.TEXT)))
    for dataset in (medium_cases, shape_cases):
        for p, f in product(dataset.PANELS, medium_cases.base.FORMATS):
            for row in dataset.episodes(p, f):
                blocked.update(fingerprint(s) for s in (*row, "".join(row)))
    output = []
    sizes = {}
    for g, make in zip(GROUPS, (symbols, words, formats), strict=True):
        rows = sorted(
            (s for s in set(make()) if fingerprint(s) not in blocked), key=fingerprint
        )
        blocked.update(map(fingerprint, rows))
        sizes[g] = len(rows)
        buf = bytearray(struct.pack("<I", len(rows)))
        for s in rows:
            b = s.encode()
            assert 512 < len(b) <= 65536
            buf += struct.pack("<I", len(b)) + b
        put(WORK / (g + ".bin"), bytes(buf))
        output.extend(rows)
    print(sizes, flush=True)
    put(TEXT, json.dumps(output, ensure_ascii=False).encode())
    pin(INPUT, dict(meta(), counts=sizes))


def target(i):
    return WORK / "train" / f"reference-{i}.bin"


def label(i):
    count = oracle(i)
    y = np.array([count(s) for s in read(TEXT)], dtype="<u4")
    actual = pair_check.values(compare.EXE, [TEXT], i, "regular")
    np.testing.assert_array_equal(y, actual, err_msg=str(i))
    assert y.min() > 0 and y.max() <= 65536
    put(target(i), passage_fit.target(i).read_bytes() + y.tobytes())
    print(i, len(y), "verified", flush=True)


def labels():
    return {
        "base": digest(passage_fit.GOLD),
        "design": digest(INPUT),
        "counter": digest(compare.EXE),
        "answers": {str(i): digest(target(i)) for i in EXACT},
    }


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def source():
    return (
        tail_fit.source().split("fn main() {")[0] + (HERE / "shape_fit.rs").read_text()
    )


def tables():
    assert source() == (WORK / "fit.rs").read_text()
    for i in EXACT:
        assert (
            pack("all0", i).read_bytes() == passage_fit.pack("t16p10", i).read_bytes()
        )
        for k in KEYS:
            b = pack(k, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
    return {
        "source": digest(WORK / "fit.rs"),
        "labels": digest(GOLD),
        "packs": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def main(op, jobs):
    verify_export()
    assert read(passage_fit.GOLD) == passage_fit.labels()
    if op == "prepare":
        prepare()
        os.environ.update(RAYON_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(label, EXACT))
        pin(GOLD, labels())
    assert all(read(INPUT)[k] == v for k, v in meta().items())
    assert read(GOLD) == labels()
    if op == "prepare":
        return
    if op == "fit":
        put(WORK / "fit.rs", source().encode())
        subprocess.run(
            ["rustc", "--edition=2024", "-O", "-Dwarnings", WORK / "fit.rs", "-o", EXE],
            check=True,
        )
        subprocess.run(
            [
                EXE,
                family_labels.DESIGN,
                family_fit.BASE,
                WORK,
                str(jobs),
                *map(str, EXACT),
            ],
            check=True,
        )
        pin(PINS, tables())
    assert read(PINS) == tables()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "fit", "check"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    main(args.op, args.jobs)
