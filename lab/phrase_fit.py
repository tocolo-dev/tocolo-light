"""Probe only short fragments from the existing calibration, fit fixed point costs."""

import argparse
import json
import re
import subprocess
from collections import Counter

import guard_benchmark as guards
import han_fit as han
import phrase_pack
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from panel_references import model
from phrase_references import DIR
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native

NATIVE = OUT / "phrase-native"
EXE = NATIVE / "target/release/v2-benchmark"
PARAMETERS = ROOT / "lab/phrase_parameters.json"
SIZE = 1 << 17
MASK = (1 << 60) - 1
MARKS = 272
DIM = 16
HAN = re.compile("[\u4e00-\u9fff]+")
KANA = re.compile("[\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f]")
RUN = re.compile(r"(.)\1{3,}", re.DOTALL)
WIDTHS = (2, 3, 4)


def path(i, kind):
    return DIR / f"{kind}-{PROFILES[i][0]}.bin"


def build():
    guards.check_frozen()
    origin = guards.NATIVE / "light"
    core = NATIVE / "light"
    for file in (
        origin / "Cargo.toml",
        origin / "build.rs",
        *(origin / "src").rglob("*"),
    ):
        if file.is_file():
            put(core / file.relative_to(origin), file.read_bytes())
    v2 = core / "src/v2"
    mod = v2 / "han.rs"
    put(mod, mod.read_bytes() + b"\npub mod phrase;\n")
    put(
        v2 / "han/phrase.rs",
        (ROOT / "lab/phrase.rs").read_bytes() + b"\npub mod packed;\n",
    )
    put(v2 / "han/phrase/packed.rs", (ROOT / "lab/packed_phrase.rs").read_bytes())
    native(True, folder=NATIVE, light=core, source="phrase_bench.rs")
    test_native(NATIVE)


def training():
    expected = json.loads(han.PARAMETERS.read_bytes())["training"]
    assert all(digest(han.DIR / k) == v for k, v in expected.items())
    return json.loads((han.DIR / "training.json").read_bytes())


def pack(text):
    key = 0
    for c in text:
        slot = ord(c) - 0x4E00 + 1
        assert 1 <= slot <= han.SYMBOLS
        key = key * 32768 + slot
    return key


def unpack(key):
    out = ""
    while key:
        key, code = divmod(key, 32768)
        assert 1 <= code <= han.SYMBOLS
        out = chr(code + 0x4E00 - 1) + out
    return out


def fragments(check):
    import numpy as np

    counts = Counter()
    for s in training():
        for part in HAN.findall(s):
            for n in WIDTHS:
                counts.update(part[i : i + n] for i in range(len(part) + 1 - n))
    keys = np.fromiter(map(pack, counts), dtype="<u8")
    freq = np.fromiter(counts.values(), dtype="<u4")
    order = np.argsort(keys)
    assert np.all(keys[order][1:] > keys[order][:-1]) and max(keys) <= MASK
    han.write(DIR / "keys.bin", keys[order].tobytes(), check)
    han.write(DIR / "frequency.bin", freq[order].tobytes(), check)
    print("Calibration spans", len(counts), counts.total(), flush=True)


def encode(i, check):
    import numpy as np

    han.verify(i)
    keys = np.fromfile(DIR / "keys.bin", dtype="<u8")
    freq = np.fromfile(DIR / "frequency.bin", dtype="<u4")
    raw = subprocess.check_output([EXE, "probe:" + model(i)])
    assert len(raw) == 1 + MARKS + len(keys)
    han.write(path(i, "probes"), raw, check)
    costs = np.frombuffer(raw, dtype="u1").astype(np.int16)
    guard = costs[0]
    marks = costs[1 : 1 + MARKS] - guard - 1
    assert np.all(abs(marks) < 128)
    truth = costs[1 + MARKS :] - guard
    assert truth.min() >= 1
    data = han.path(i, "pairs").read_bytes()
    prices = np.frombuffer(data, dtype="<u2", count=han.SYMBOLS)
    bits = np.frombuffer(data, dtype="u1", offset=2 * han.SYMBOLS)
    total = np.zeros(len(keys), dtype=np.int16)
    previous = np.zeros(len(keys), dtype=np.int32)
    used = np.zeros(len(keys), dtype=bool)
    default = total.copy()
    # Count each pair discount at most once. Greedy from the right and
    # greedy from the left have the same maximum cardinality for length 2.
    for shift in range(0, 60, 15):
        code = ((keys >> shift) & 32767).astype(np.int32)
        active = code != 0
        price = np.where(active, prices[code - 1], 0)
        total += np.where(active, 1 + (price >> 12), 0).astype(np.int16)
        rank = (price & 4095).astype(np.int32)
        slot = rank * 4096 + previous
        hit = ((bits[slot // 8] >> (slot % 8)) & 1) != 0
        used = hit & ~used
        default += used
        previous = rank
    savings = total - truth
    assert savings.max() <= 15
    useful = np.flatnonzero(savings > default)
    priority = (savings[useful] - default[useful]) * freq[useful].astype(np.int64)
    # A displaced phrase is a miss. No false hit can change a count.
    order = useful[np.lexsort((keys[useful], -priority))]
    slots = (keys[order] * np.uint64(0x9E3779B97F4A7C15)) >> 47
    indexes, first = np.unique(slots, return_index=True)
    chosen = order[first]
    entries = np.zeros(SIZE, dtype="<u8")
    entries[indexes] = keys[chosen] | (savings[chosen].astype(np.uint64) << 60)
    output = marks.astype("i1").tobytes() + entries.tobytes()
    han.write(path(i, "words"), output, check)
    print(
        PROFILES[i][0],
        "guard",
        guard,
        "useful",
        len(useful),
        "stored",
        len(first),
        flush=True,
    )


def unpack_data(i):
    data = path(i, "words").read_bytes()
    assert len(data) == MARKS + 8 * SIZE
    table = {}
    positions = (*range(0x2000, 0x2070), *range(0x3000, 0x3040), *range(0xFF01, 0xFF61))
    marks = {
        chr(code): n - (256 if n > 127 else 0)
        for code, n in zip(positions, data[:MARKS], strict=True)
    }
    for pos in range(MARKS, len(data), 8):
        word = int.from_bytes(data[pos : pos + 8], "little")
        if word:
            key = word & MASK
            assert key * 0x9E3779B97F4A7C15 % (1 << 64) >> 47 == (pos - MARKS) // 8
            term = unpack(key)
            assert len(term) in WIDTHS and word >> 60
            table[term] = word >> 60
    return han.path(i, "pairs").read_bytes(), marks, table


def features(s, model_data):
    """Unbounded lists and literal substring lookups, separate from Rust."""
    if KANA.search(s):
        return None
    data, marks, words = model_data
    x = han.recount(s, data)
    best = [0] * 3
    for piece in HAN.findall(s):
        codes = [
            int.from_bytes(data[j : j + 2], "little") % 4096
            for j in (2 * (ord(c) - 0x4E00) for c in piece)
        ]
        history = [[0], [0], [0]]
        for end in range(1, len(piece) + 1):
            edge = 0
            if end >= 2:
                slot = codes[end - 2] * 4096 + codes[end - 1]
                edge = data[2 * han.SYMBOLS + slot // 8] >> (slot % 8) & 1
            bonus = [0, 0]
            for n in range(2, min(4, end) + 1):
                bonus.append(
                    max(edge if n == 2 else 0, words.get(piece[end - n : end], 0))
                )
            for n, h in zip(WIDTHS, history, strict=True):
                value = h[-1]
                for k in range(2, min(n, end) + 1):
                    value = max(value, h[end - k] + bonus[k])
                h.append(value)
        for j, h in enumerate(history):
            best[j] += h[-1]
    for a, b in zip([x[3], *best[:2]], best, strict=True):
        assert b >= a
        x.append(b - a)
    x.append(sum(marks.get(c, 0) for c in s))
    return x


def solve(x, y, n):
    import numpy as np

    matrix = np.column_stack((x, np.ones(len(y)))).astype(np.float64)
    matrix[:, 11 + n : 15] = 0
    center = np.array(
        [1, 1, 0, -1, 0, 0, 0.28, 0.33, 0.2, 0.65, 1, 1.5, -1, -1, -1, 1, 0]
    )
    scale = np.maximum(16, y)
    weights = 1 / scale
    ridge = 2 * np.eye(matrix.shape[1])
    for _ in range(12):
        left = matrix.T * weights
        coeff = np.linalg.solve(left @ matrix + ridge, left @ y + ridge @ center)
        weights = 1 / (
            scale * np.maximum(1, np.abs(matrix @ coeff - y) / (0.6 * np.sqrt(scale)))
        )
    assert np.isfinite(coeff).all()
    result = np.rint(4096 * coeff)
    assert (abs(result) < 32768).all()
    return result.astype("<i2")


def fit(i, check):
    import numpy as np

    texts = training()
    raw = subprocess.check_output([EXE, "features:" + model(i)])
    matrix = np.frombuffer(raw, dtype="<i4").reshape(-1, DIM + 2)
    arg = unpack_data(i)
    expected = [
        [j, int(bool(RUN.search(s))), *x]
        for j, s in enumerate(texts)
        if (x := features(s, arg)) is not None
    ]
    np.testing.assert_array_equal(matrix, expected)
    y = np.fromfile(han.DIR / "labels.bin", dtype="<u4").reshape(-1, len(EXACT))
    assert len(y) == len(texts)
    # Split runs use the old byte scorer. Keep them out of the plain fit.
    keep = (matrix[:, 1] == 0) & (
        4 * matrix[:, 2] >= np.array([len(texts[j].encode()) for j in matrix[:, 0]])
    )
    labels = y[matrix[keep, 0], EXACT.index(i)].astype(np.float64)
    assert len(labels) > 5000
    payload = b"".join(solve(matrix[keep, 2:], labels, n).tobytes() for n in WIDTHS)
    han.write(path(i, "features"), raw, check)
    han.write(path(i, "coefficients"), payload, check)
    linear = solve(phrase_pack.folded(matrix[keep, 2:]), labels, 4)
    han.write(path(i, "folded"), linear.tobytes(), check)
    lookup = phrase_pack.table(
        arg[0],
        arg[2],
        pack,
        np.fromfile(DIR / "keys.bin", dtype="<u8"),
        np.fromfile(DIR / "frequency.bin", dtype="<u4"),
    )
    han.write(path(i, "ending"), lookup, check)
    print(PROFILES[i][0], len(expected), "verified", len(labels), "used", flush=True)


def manifest():
    import numpy as np

    data = {}
    for i in EXACT:
        words = np.fromfile(path(i, "words"), dtype="<u8", offset=MARKS)
        keys = words & MASK
        lengths = {
            str(n): int(((keys >= 1 << (15 * (n - 1))) & (keys < 1 << (15 * n))).sum())
            for n in WIDTHS
        }
        data[PROFILES[i][0]] = {
            "digests": {
                k: digest(path(i, k))
                for k in (
                    "probes",
                    "words",
                    "features",
                    "coefficients",
                    "folded",
                    "ending",
                )
            },
            "stored": lengths,
        }
    return {
        "reference": BASE,
        "prior": digest(han.PARAMETERS),
        "sources": {
            name: digest(ROOT / "lab" / name)
            for name in (
                "phrase_fit.py",
                "phrase_pack.py",
                "packed_phrase.rs",
                "phrase.rs",
                "phrase_bench.rs",
            )
        },
        "fragments": {k: digest(DIR / k) for k in ("keys.bin", "frequency.bin")},
        "distinct": (DIR / "keys.bin").stat().st_size // 8,
        "parameters": data,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("build", "keys", "probe", "fit", "manifest")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--family", choices=[PROFILES[i][0] for i in EXACT])
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "build":
            build()
        elif task == "keys":
            fragments(args.check)
        elif task == "manifest":
            export(PARAMETERS, manifest(), args.check)
        else:
            for idx in EXACT:
                if not args.family or PROFILES[idx][0] == args.family:
                    (encode if task == "probe" else fit)(idx, args.check)
