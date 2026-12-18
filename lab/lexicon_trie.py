"""Store each suffix once. Extend a match by one scalar with an offset and a tag."""

import argparse
from collections import defaultdict
from functools import lru_cache

import lexicon_fit as fit
import numpy as np
from boundary_report import export
from energy import digest
from lexicon_fit import ALPHABET, EXACT, RANK, han, path
from profiles import PROFILES, ROOT

FILES = {"training-trie": "trained", "proposal-trie": "extended"}
PARAMETERS = ROOT / "lab/lexicon_trie_parameters.json"
BASE = 1 << 15
TAG = (1 << 22) - 1


def pack(phrases):
    """Nodes longer than one scalar use their occupied slot as an identifier."""
    suffixes = sorted({w[j:] for w in phrases for j in range(len(w) - 1)})
    pairs = [(RANK[w[0]], w[1:]) for w in suffixes]
    for bits in range(max(15, (len(pairs) * 2).bit_length()), 22):
        shifts = fit.layout(pairs, bits)
        if shifts is not None:
            break
    else:
        raise ValueError("Trie did not fit")
    occupied = {w: (shifts[w[1:]] + RANK[w[0]]) % (1 << bits) for w in suffixes}
    assert len(set(occupied.values())) == len(suffixes)
    masks = defaultdict(int)
    for first, rest in pairs:
        masks[rest] |= 1 << (first % 16)
    starts = np.array([shifts.get(c, 0) for c in ALPHABET], dtype="<u4")
    slots = np.zeros(1 << bits, dtype="<u8")
    for w, pos in occupied.items():
        parent = w[1:]
        tag = RANK[parent] if len(parent) == 1 else BASE + occupied[parent]
        value = phrases.get(w, 0)
        assert 0 < tag <= TAG and 0 <= value < 32
        slots[pos] = tag | (value << 22) | (shifts.get(w, 0) << 27) | (masks[w] << 48)
    return len(slots).to_bytes(4, "little") + starts.tobytes() + slots.tobytes()


def unpack(data):
    """Recover all strings from parent pointers and check every outgoing mask."""
    count = int.from_bytes(data[:4], "little")
    assert BASE <= count <= 1 << 21 and count & (count - 1) == 0
    shifts = np.frombuffer(data, "<u4", len(ALPHABET), 4)
    cells = np.frombuffer(data, "<u8", offset=4 + shifts.nbytes)
    assert len(cells) == count and shifts.max() < count
    masks = defaultdict(int)

    @lru_cache(None)
    def key(node):
        if node < BASE:
            assert 1 <= node <= len(ALPHABET)
            return ALPHABET[node - 1]
        pos = node - BASE
        parent = int(cells[pos]) & TAG
        assert parent
        s = key(parent)
        start = (
            int(shifts[parent - 1])
            if parent < BASE
            else (int(cells[parent - BASE]) >> 27) & ((1 << 21) - 1)
        )
        assert start < count
        prev = (pos - start) % count
        assert 1 <= prev <= len(ALPHABET)
        masks[parent] |= 1 << (prev % 16)
        return ALPHABET[prev - 1] + s

    terms = {}
    nodes = np.flatnonzero(cells).tolist()
    for j in nodes:
        w = key(j + BASE)
        assert 2 <= len(w) <= 10 and w not in terms
        v = (int(cells[j]) >> 22) & 31
        if v:
            terms[w] = v
    for j in nodes:
        assert int(cells[j]) >> 48 == masks[j + BASE]
    assert len(nodes) == len({t[i:] for t in terms for i in range(len(t) - 1)})
    key.cache_clear()
    return terms


def build(i, check):
    from lexicon_report import unpack as original

    for target, source in FILES.items():
        words = original(path(i, source).read_bytes())
        data = pack(words)
        assert unpack(data) == words
        han.write(path(i, target), data, check)
        print(
            PROFILES[i][0], target, len(words), "prices", len(data), "bytes", flush=True
        )


def manifest():
    return {
        "source": digest(ROOT / "lab/lexicon_trie.py"),
        "layout": digest(ROOT / "lab/lexicon_fit.py"),
        "parameters": {
            PROFILES[i][0]: {
                k: {
                    "original": digest(path(i, source)),
                    "sha256": digest(path(i, k)),
                    "bytes": path(i, k).stat().st_size,
                }
                for k, source in FILES.items()
            }
            for i in EXACT
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--family")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    subset = [i for i in EXACT if not args.family or PROFILES[i][0] == args.family]
    assert subset
    for i in subset:
        build(i, args.check)
    if not args.family:
        export(PARAMETERS, manifest(), args.check)
