"""Build independent character and phrase prices for Japanese and Chinese."""

import argparse
import re
import subprocess
from collections import Counter

import han_fit as han
import phrase_benchmark as old
import phrase_pack
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from kana_references import DIR
from panel_references import model
from profiles import PROFILES, ROOT
from v2_benchmark import native

NATIVE = OUT / "kana-native"
EXE = NATIVE / "target/release/v2-benchmark"
PARAMETERS = ROOT / "lab/kana_parameters.json"
SOURCES = ("codes.bin", "keys.bin", "frequency.bin")
TABLES = ("singles", "observed", "small", "expanded")
ZONES = (
    (0x4E00, 0x9FFF),
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF65, 0xFF9F),
    (0x3000, 0x303F),
    (0xFF01, 0xFF64),
    (0x2000, 0x206F),
)
ALPHABET = "".join(chr(cp) for start, end in ZONES for cp in range(start, end + 1))
RANK = {c: i + 1 for i, c in enumerate(ALPHABET)}
SCRIPTS = {c for lo, hi in ZONES[:4] for c in map(chr, range(lo, hi + 1))}
SYMBOLS = re.compile("[" + "".join(chr(a) + "-" + chr(b) for a, b in ZONES) + "]+")
LOW = 32767


def path(i, kind):
    return DIR / f"{kind}-{PROFILES[i][0]}.bin"


def build():
    old.check_frozen()
    base = old.NATIVE / "light"
    core = NATIVE / "light"
    for file in (base / "Cargo.toml", base / "build.rs", *(base / "src").rglob("*")):
        if file.is_file():
            put(core / file.relative_to(base), file.read_bytes())
    v2 = core / "src/v2"
    mod = v2 / "mod.rs"
    put(mod, mod.read_bytes() + b"\npub mod kana;\n")
    put(v2 / "kana.rs", (ROOT / "lab/kana.rs").read_bytes())
    native(True, folder=NATIVE, light=core, source="kana_bench.rs")
    test_native(NATIVE)


def encode(s):
    key = 0
    for c in s:
        key = (key << 15) | RANK[c]
    return key


def decode(key):
    parts = []
    while key:
        key, code = divmod(key, 1 << 15)
        assert 1 <= code <= len(ALPHABET)
        parts.append(ALPHABET[code - 1])
    return "".join(parts[::-1])


def product(left, right):
    return ((left[:, None] << 15) | right).ravel()


def supplementary():
    import numpy as np

    ranks = np.fromfile(han.DIR / "ranks.bin", "<u2").astype(np.uint64)
    assert len(ranks) == 4095
    core = ranks - 0x4E00 + 1
    kana = np.array(
        [RANK[c] for c in ALPHABET[han.SYMBOLS :] if c in SCRIPTS], np.uint64
    )
    marks = np.array([RANK[c] for c in ALPHABET if c not in SCRIPTS], np.uint64)
    all_symbols = np.concatenate((core, kana, marks))
    yield product(kana, all_symbols)
    yield product(np.concatenate((core, marks)), kana)
    # Hiragana and katakana triples, each within its own syllabary.
    for lo in (0x3041, 0x30A1):
        ids = np.array([RANK[chr(c)] for c in range(lo, lo + 86)], np.uint64)
        yield product(product(ids, ids), ids)


def keys(check):
    import machine_fit
    import numpy as np

    assert len(RANK) == len(ALPHABET) <= LOW
    assert RANK["\u9fff"] == han.SYMBOLS
    (texts, _, _), _ = machine_fit.data()
    assert len(texts) == 894014
    freq = Counter()
    for data in texts:
        if not data.isascii():
            for run in SYMBOLS.findall(data.decode()):
                for n in (2, 3, 4):
                    freq.update(
                        run[start : start + n] for start in range(len(run) + 1 - n)
                    )
    seen = np.fromiter(map(encode, freq), dtype=np.uint64)
    all_keys = np.unique(np.concatenate((seen, *supplementary())))
    locations = np.searchsorted(all_keys, seen)
    assert np.array_equal(all_keys[locations], seen)
    weight = np.zeros(len(all_keys), dtype="<u4")
    weight[locations] = np.fromiter(freq.values(), dtype=np.uint32)
    assert np.count_nonzero(weight) == len(seen)
    print(len(seen), "distinct observed,", len(all_keys), "total", flush=True)
    for name, raw in zip(
        SOURCES,
        (
            ALPHABET.encode("utf-16le"),
            all_keys.astype("<u8").tobytes(),
            weight.tobytes(),
        ),
        strict=True,
    ):
        han.write(DIR / name, raw, check)


def useful(costs):
    # Compare against all proper partitions, leaving unmatched positions
    # at their isolated prices. An optimal cover with at most four inputs
    # is either one triple, one pair or two disjoint pairs.
    for k, v in costs.items():
        if k < 1 << 30:
            yield k, v, v
            continue
        outer = costs.get(k >> 15, 0)
        last = costs.get(k & ((1 << 30) - 1), 0)
        if k < 1 << 45:
            alt = max(outer, last)
        else:
            alt = max(
                outer,
                costs.get(k & ((1 << 45) - 1), 0),
                costs.get((k >> 15) & ((1 << 30) - 1), 0),
                costs.get(k >> 30, 0) + last,
            )
        if v > alt:
            yield k, v, v - alt


def pack(rates, frequency, bits):
    import numpy as np

    rows = sorted(
        rates, key=lambda row: (-(frequency.get(row[0], 0) * row[2]), -row[2], row[0])
    )
    slots = np.zeros(1 << bits, dtype="<u8")
    for key, value, _ in rows:
        j = ((key * 0x9E3779B97F4A7C15) % (1 << 64)) >> (64 - bits)
        if not slots[j]:
            assert 0 < value < 16
            slots[j] = (value << 60) | key
    return slots.tobytes()


def probe(i, check):
    payload = subprocess.check_output([EXE, "probe:" + model(i)])
    han.write(path(i, "probe"), payload, check)
    print(PROFILES[i][0], len(payload), "probes", flush=True)


def compile_family(i, check):
    import numpy as np

    keys = np.fromfile(DIR / "keys.bin", "<u8")
    freq = np.fromfile(DIR / "frequency.bin", "<u4")
    guarded = np.fromfile(path(i, "probe"), "u1").astype(np.int16)
    assert len(guarded) == len(ALPHABET) + len(keys)
    data = han.path(i, "pairs").read_bytes()
    old_prices = np.frombuffer(data, "<u2", han.SYMBOLS)
    diff = guarded[: han.SYMBOLS] - (old_prices >> 12).astype(np.int16) - 1
    assert diff.min() == diff.max()
    prices = (guarded[: len(ALPHABET)] - diff[0]).clip(0)
    assert prices.max() <= 8
    han.write(path(i, "singles"), prices.astype("u1").tobytes(), check)
    lookup = np.r_[np.int16(0), prices]
    isolated = sum(lookup[(keys >> shift) & LOW] for shift in (0, 15, 30, 45))
    actual = (guarded[len(ALPHABET) :] - diff[0]).clip(0)
    gain = isolated - actual
    assert gain.max() <= 15
    ok = gain > 0
    rewards = dict(zip(keys[ok].tolist(), gain[ok].tolist(), strict=True))
    counts = dict(zip(keys[ok].tolist(), freq[ok].tolist(), strict=True))
    base = {k: v for k, v in rewards.items() if counts[k]}
    filtered = list(useful(base))
    han.write(path(i, "observed"), pack(filtered, counts, 17), check)
    # Bring in the previous exhaustive calibration of ordered Han pairs.
    # These agree on all directly probed pairs that also have the one-bit saving.
    pairs = phrase_pack.pair_costs(data, {}, encode)
    prior_keys = np.array(sorted(pairs), dtype=np.uint64)
    locs = np.searchsorted(keys, prior_keys)
    assert (locs < len(keys)).all()
    common = locs[keys[locs] == prior_keys]
    assert np.all(gain[common] >= 1)
    for k, v in pairs.items():
        rewards.setdefault(k, v)
    expanded = list(useful(rewards))
    for name, bits in (("small", 15), ("expanded", 17)):
        han.write(path(i, name), pack(expanded, counts, bits), check)
    print(
        PROFILES[i][0],
        len(base),
        len(filtered),
        len(rewards),
        len(expanded),
        flush=True,
    )


def manifest():
    import numpy as np

    source = ("kana.rs", "kana_bench.rs", "kana_fit.py", "phrase_pack.py")
    params = {}
    for i in EXACT:
        counts = {}
        for k in TABLES[1:]:
            words = np.fromfile(path(i, k), "<u8") & ((1 << 60) - 1)
            counts[k] = [
                int(
                    np.count_nonzero(
                        (words >= (1 << ((n - 1) * 15))) & (words < (1 << (n * 15)))
                    )
                )
                for n in (2, 3, 4)
            ]
        params[PROFILES[i][0]] = {
            "stored": counts,
            "hashes": {k: digest(path(i, k)) for k in ("probe", *TABLES)},
        }
    freq = np.fromfile(DIR / "frequency.bin", "<u4")
    return {
        "sources": {k: digest(ROOT / "lab" / k) for k in source},
        "training": {k: digest(DIR / k) for k in SOURCES},
        "parameters": params,
        "distinct": len(freq),
        "observed": int(np.count_nonzero(freq)),
        "scalars": len(ALPHABET),
        "parent": digest(han.PARAMETERS),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks", nargs="+", choices=("build", "keys", "probe", "compile", "manifest")
    )
    cli.add_argument("--family")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    subset = tuple(i for i in EXACT if not args.family or PROFILES[i][0] == args.family)
    assert subset
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "build":
            build()
        elif task == "keys":
            keys(args.check)
        elif task == "manifest":
            assert not args.family
            export(PARAMETERS, manifest(), args.check)
        else:
            for i in subset:
                (probe if task == "probe" else compile_family)(i, args.check)
