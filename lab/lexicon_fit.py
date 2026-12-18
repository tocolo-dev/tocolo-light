"""Compile short disjoint phrase savings from calibration or optional offline hints."""

import argparse
import re
import subprocess
from collections import Counter, defaultdict
from functools import cache

import han_fit as han
import kana_benchmark as old
import kana_fit as kana
import phrase_pack
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from lexicon_references import DIR
from panel_references import bpe, model
from profiles import PROFILES, ROOT
from v2_benchmark import native

NATIVE = OUT / "lexicon-native"
EXE = NATIVE / "target/release/v2-benchmark"
PARAMETERS = ROOT / "lab/lexicon_parameters.json"
HANGUL = "".join(chr(c) for c in range(0xAC00, 0xD7A4))
ALPHABET = kana.ALPHABET + HANGUL + " "
SCRIPT = kana.SCRIPTS | set(HANGUL)
RANK = {c: i + 1 for i, c in enumerate(ALPHABET)}
SYMBOLS = re.compile("[" + re.escape(ALPHABET) + "]+")
assert len(RANK) == len(ALPHABET) == 32708
FILES = ("codes.bin", "calibration.bin")
TABLES = ("cost", "trained", "extended")
MAXIMUM = 10


def path(i, name):
    return DIR / f"{name}-{PROFILES[i][0]}.bin"


def build():
    old.check_frozen()
    source = old.NATIVE / "light"
    core = NATIVE / "light"
    for file in (
        source / "Cargo.toml",
        source / "build.rs",
        *(source / "src").rglob("*"),
    ):
        if file.is_file():
            put(core / file.relative_to(source), file.read_bytes())
    v2 = core / "src/v2"
    mod = v2 / "mod.rs"
    put(mod, mod.read_bytes() + b"\npub mod lexicon;\n")
    put(v2 / "lexicon.rs", (ROOT / "lab/lexicon.rs").read_bytes())
    native(True, folder=NATIVE, light=core, source="lexicon_bench.rs")
    test_native(NATIVE)


def serialize(records):
    return b"".join(s.encode() + b"\0" for s in sorted(records))


def load(p):
    parts = p.read_bytes().decode().split("\0")
    assert parts.pop() == ""
    return parts


def phrases(s):
    for chunk in SYMBOLS.findall(s):
        for start in range(len(chunk) - 1):
            for width in range(2, min(MAXIMUM, len(chunk) - start) + 1):
                v = chunk[start : start + width]
                if width <= 4 and all(c in kana.RANK for c in v):
                    continue  # All such observed keys already have prices.
                if not v.isascii() and not old.previous.fit.RUN.search(v):
                    yield v


def calibration(check):
    import machine_fit

    (texts, _, _), _ = machine_fit.data()
    assert len(texts) == 894014
    counts = Counter()
    for t in texts:
        if not t.isascii():
            counts.update(phrases(t.decode()))
    keep = {s for s, n in counts.items() if len(s) <= 4 or n >= 3}
    han.write(DIR / "codes.bin", ALPHABET.encode("utf-16le"), check)
    han.write(DIR / "calibration.bin", serialize(keep), check)
    print(len(keep), "additional training keys", flush=True)


def forms(i):
    """Decoded ordinary forms are query proposals. Keep no rank or token ID."""
    import tiktoken
    import tokenizers

    routes = old.SOURCE / "methods.tsv"
    assert digest(routes) == old.pinned()["methods.tsv"]
    route = routes.read_text().splitlines()[i].split("\t")[-1]
    kind, _, key = route.partition(":")
    p = ROOT / "target/assets" / key
    if key:
        assert digest(p) == key
    if kind == "tokenizer.json":
        enc = tokenizers.Tokenizer.from_file(str(p))
        for j in range(enc.get_vocab_size(with_added_tokens=False)):
            yield enc.decode([j], skip_special_tokens=False)
    else:
        if i in (0, 1):
            enc = tiktoken.encoding_for_model(model(i))
            assert enc.name == route
        else:
            enc = bpe(kind, p, model(i))
        for b in enc.token_byte_values():
            yield b.decode(errors="replace")


@cache
def calibrated():
    return set(load(DIR / "calibration.bin"))


def hints(i, check):
    found = {
        s
        for s in forms(i)
        if 2 <= len(s) <= MAXIMUM and not s.isascii() and SYMBOLS.fullmatch(s)
    }
    found -= calibrated()
    han.write(path(i, "hints"), serialize(found), check)
    print(PROFILES[i][0], len(found), "additional proposals", flush=True)


def probe(i, check):
    payload = subprocess.check_output([EXE, "probe:" + model(i)])
    han.write(path(i, "probe"), payload, check)
    print(PROFILES[i][0], len(payload), "probes", flush=True)


def previous(i):
    """Rebuild all positive savings before collisions in the old 17-bit table."""
    import numpy as np

    keys = np.fromfile(kana.DIR / "keys.bin", "<u8")
    guarded = np.fromfile(kana.path(i, "probe"), "u1").astype(np.int16)
    prices = np.fromfile(kana.path(i, "singles"), "u1").astype(np.int16)
    diff = guarded[: han.SYMBOLS] - prices[: han.SYMBOLS]
    assert diff.min() == diff.max()
    lookup = np.r_[np.int16(0), prices]
    gain = sum(lookup[(keys >> k) & 32767] for k in (0, 15, 30, 45)) - (
        guarded[len(prices) :] - diff[0]
    ).clip(0)
    keep = gain > 0
    pairs = phrase_pack.pair_costs(han.path(i, "pairs").read_bytes(), {}, kana.encode)
    for k, v in zip(keys[keep].tolist(), gain[keep].tolist(), strict=True):
        pairs[k] = v
    return {kana.decode(k): v for k, v in pairs.items()}, int(diff[0])


def savings(i):
    """Measure the intercept and price every proposal using identical digit guards."""
    from statistics import median

    probe = path(i, "probe").read_bytes()
    size = len(ALPHABET)
    singles = probe[:size]
    plain = probe[size : 2 * size]
    base, guard = previous(i)
    isolated = bytes(max(v - guard, 0) for v in singles)
    assert isolated[: len(kana.ALPHABET)] == kana.path(i, "singles").read_bytes()
    assert max(isolated) <= 8
    offset = median(
        a - b for c, a, b in zip(ALPHABET, plain, isolated, strict=True) if c in SCRIPT
    )
    assert offset in (0, 1)
    table = bytes([int(offset)]) + isolated
    training = load(DIR / "calibration.bin")
    more = load(path(i, "hints"))
    values = probe[2 * size :]
    known = dict(zip(ALPHABET, isolated, strict=True))

    def add(mapping, words, rates):
        for v, p in zip(words, rates, strict=True):
            amount = sum(known[c] for c in v) - max(p - guard, 0)
            if amount > 0:
                if v in mapping:
                    assert amount >= mapping[v]
                mapping[v] = amount

    add(base, training, values[: len(training)])
    extended = base.copy()
    add(extended, more, values[len(training) :])
    return table, base, extended


def essential(candidates):
    """Discard a discount when non-overlapping proper substrings save at least as much."""
    items = {}
    for s, v in sorted(candidates.items(), key=lambda t: len(t[0])):
        best = [0]
        for end in range(1, len(s) + 1):
            price = best[-1]
            for j in range(end - 1):
                price = max(price, best[j] + items.get(s[j:end], 0))
            best.append(price)
        if v > best[-1]:
            items[s] = v
    return items


def layout(pairs, bits):
    """Find row offsets where every pair occupies its own slot, or retry larger."""
    size = 1 << bits
    mask = (1 << size) - 1
    row = defaultdict(list)
    for a, b in pairs:
        row[b].append(a)
    occupied = 0
    starts = {}
    for b, entries in sorted(row.items(), key=lambda t: (-len(t[1]), t[0])):
        # Bit j is one if placing this row at j would collide with another row.
        joined = occupied | (occupied << size)
        unavailable = 0
        for a in entries:
            unavailable |= joined >> a
        free = mask & ~unavailable
        if not free:
            return None
        shift = (free & -free).bit_length() - 1
        starts[b] = shift
        for a in entries:
            occupied |= 1 << ((a + shift) & (size - 1))
    assert occupied.bit_count() == len(pairs)
    return starts


def pack(items):
    import numpy as np

    rows = defaultdict(list)
    for key, v in items.items():
        a, b = (RANK[c] for c in key[-2:])
        rows[a, b].append((key, v))
    for bits in range(max(15, (len(rows) * 2).bit_length()), 23):
        shifts = layout(rows, bits)
        if shifts is not None:
            break
    else:
        raise ValueError("Could not place every pair")
    bases = np.zeros(len(ALPHABET), dtype="<u4")
    for tag, shift in shifts.items():
        bases[tag - 1] = shift
    slots = np.zeros(1 << bits, dtype="<u8")
    extra = bytearray()
    for (a, b), words in sorted(rows.items()):
        index = (a + shifts[b]) & (len(slots) - 1)
        assert not slots[index]
        start = len(extra) // 16
        pair = bloom = 0
        for key, amount in sorted(words, key=lambda t: (len(t[0]), t[0])):
            if len(key) == 2:
                pair = amount
            else:
                assert 3 <= len(key) <= MAXIMUM and 0 < amount < 32
                prefix = 0
                for c in key[:-2]:
                    prefix = (prefix << 15) | RANK[c]
                bloom |= 1 << (prefix & 15)
                cell = prefix | ((len(key) - 3) << 120) | (amount << 123)
                extra.extend(cell.to_bytes(16, "little"))
        n = len(extra) // 16 - start
        assert pair < 16 and start < 65536 and n < 4096
        slots[index] = b | (pair << 16) | (n << 20) | (start << 32) | (bloom << 48)
    return len(slots).to_bytes(4, "little") + bases.tobytes() + slots.tobytes() + extra


def compile_family(i, check):
    table, base, extended = savings(i)
    han.write(path(i, "cost"), table, check)
    for k, records in (("trained", base), ("extended", extended)):
        used = essential(records)
        data = pack(used)
        han.write(path(i, k), data, check)
        print(
            PROFILES[i][0], k, len(used), "discounts,", len(data), "bytes", flush=True
        )


def manifest():
    params = {}
    for i in EXACT:
        details = {}
        for name in ("trained", "extended"):
            file = path(i, name)
            n = int.from_bytes(file.read_bytes()[:4], "little")
            more = file.stat().st_size - 4 - len(ALPHABET) * 4 - 8 * n
            assert more >= 0 and more % 16 == 0
            details[name] = {
                "slots": n,
                "longer": more // 16,
                "bytes": file.stat().st_size,
            }
        params[PROFILES[i][0]] = {
            "prefix": path(i, "cost").read_bytes()[0],
            "hashes": {k: digest(path(i, k)) for k in ("hints", "probe", *TABLES)},
            "indices": details,
        }
    source = ("lexicon_fit.py", "lexicon.rs", "lexicon_bench.rs")
    return {
        "previous": digest(old.FROZEN),
        "sources": {k: digest(ROOT / "lab" / k) for k in source},
        "calibration": {k: digest(DIR / k) for k in FILES},
        "keys": len(calibrated()),
        "characters": len(ALPHABET),
        "parameters": params,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("build", "calibration", "hints", "probe", "compile", "manifest"),
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--family")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    subset = tuple(i for i in EXACT if not args.family or PROFILES[i][0] == args.family)
    assert subset
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        if task == "build":
            build()
        elif task == "calibration":
            calibration(args.check)
        elif task == "manifest":
            assert not args.family
            export(PARAMETERS, manifest(), args.check)
        else:
            for i in subset:
                {"hints": hints, "probe": probe, "compile": compile_family}[task](
                    i, args.check
                )
