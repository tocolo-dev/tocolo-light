"""Add alternate spellings to learned pieces for the four NFC tokenizer routes."""

import argparse
import functools
import itertools
import json
import unicodedata as ud

from command_fit import COMMANDS, DATA, calibration
from energy import digest
from piece_fit import build
from profiles import PROFILES, ROOT

NFC = ("qwen3", "qwen3.5", "minimax", "command-a")


@functools.cache
def forms(ch):
    """Recompose prefixes in each canonically equivalent accent order."""
    nfd = ud.normalize("NFD", ch)
    if ch == nfd or not any(map(ud.combining, nfd)):
        return (ch,)
    assert len(nfd) <= 4
    options = {ch, nfd}
    for marks in itertools.permutations(nfd[1:]):
        part = nfd[0] + "".join(marks)
        for j in range(1, len(part)):
            seq = ud.normalize("NFC", part[:j]) + part[j:]
            if ud.normalize("NFC", seq) == ch:
                options.add(seq)
    return tuple(sorted(options))


def variants(original):
    new = set()
    for raw in original:
        if raw.isascii():
            continue
        # Tokens may contain part of a code point at either end. Preserve
        # those bytes exactly while expanding complete interior scalars.
        s = raw.decode(errors="surrogateescape")
        if not ud.is_normalized("NFC", s):
            continue
        nfd = ud.normalize("NFD", s)
        if s == nfd or not any(map(ud.combining, nfd)):
            continue
        # Bound combinations per piece. Always cover full decomposition
        # and each one-character substitution.
        candidates = {nfd}
        for i, c in enumerate(s):
            for alt in forms(c):
                if alt != c:
                    candidates.add(s[:i] + alt + s[i + 1 :])
        choices = itertools.product(*map(forms, s))
        candidates.update("".join(row) for row in itertools.islice(choices, 32))
        for text in candidates:
            key = text.encode(errors="surrogateescape")
            if (
                2 <= len(key) <= 64
                and key not in original
                and ud.normalize("NFC", text) == s
            ):
                new.add(key)
    return sorted(new)


def expand(i, dump):
    route = (
        (COMMANDS.folder / "methods.tsv").read_text().splitlines()[i].split("\t")[-1]
    )
    nfc = False
    if route.startswith("tokenizer.json:"):
        sha = route.split(":")[1]
        path = ROOT / "target/assets" / sha
        assert digest(path) == sha
        nfc = json.loads(path.read_bytes())["normalizer"] == {"type": "NFC"}
    assert nfc == (PROFILES[i][0] in NFC)
    if not nfc:
        return []
    parts = set()
    pos = 0
    while pos < len(dump):
        n = dump[pos]
        assert 2 <= n <= 64
        parts.add(dump[pos + 1 : pos + 1 + n])
        pos += 1 + n
    assert pos == len(dump)
    return variants(parts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    build(cli.parse_args().check, dest=DATA, source=calibration, expand=expand)
