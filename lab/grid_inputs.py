"""Reserve edits of earlier documents before evaluating the anchored samples."""

import argparse
import json
import random
from collections import Counter

from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import pack
from lexicon_references import SOURCE, pinned
from panel_references import reference
from profiles import PROFILES, ROOT

DIR = OUT / "grid"
INPUT = DIR / "edits.json"
KEYS = DIR / "edits-tags.json"
PANEL = DIR / "sources.json"
LABELS = DIR / "labels.json"
SEED = 0xAB41278
REQUESTS = 24
# A prefix ends on or just below the indicated byte offset. The
# following Unicode scalar crosses it. Include lookaround and interior
# pair offsets, plus places where one scorer starts to fade out.
LIMITS = (
    128,
    135,
    384,
    512,
    2048,
    2052,
    2055,
    3072,
    4096,
    4103,
    8197,
    16389,
    32767,
    32773,
    65541,
    131071,
    131077,
)
BANDS = (
    (164, 363),
    (567, 1912),
    (2310, 2990),
    (3383, 3920),
    (4531, 7811),
    (9343, 15786),
    (18860, 31215),
    (35513, 62050),
    (69821, 125163),
)
SOURCES = ("everyday", "practical", "documents", "longform")
NAMES = ("before", "prefix", "append", "after", "front", "middle")


def block(text, at, pos):
    """The added scalar is the same at all three edit positions."""
    raw = text.encode()
    assert 0 <= at and at + pos + 12 <= len(raw)
    while raw[at] & 192 == 128:
        at += 1
    cut = at + pos
    while raw[cut] & 192 == 128:
        cut -= 1
    s = raw[at:cut].decode()
    rest = raw[cut : cut + 8].decode(errors="ignore")
    assert len(s) >= 2 and len(rest) >= 2
    c = rest[0]
    mid = len(s) // 2
    edits = (s[:-1], s, s + c, s + rest[:2], c + s, s[:mid] + c + s[mid:])
    assert len(s.encode()) <= pos < len(edits[2].encode())
    assert len({len(edits[i].encode()) for i in (2, 4, 5)}) == 1
    return edits


def groups(name, texts, limit=REQUESTS):
    sizes = [len(s.encode()) for s in texts]
    rng = random.Random(f"{SEED}/{name}")
    for lo, hi in [*((x, x) for x in LIMITS), *BANDS]:
        choices = [i for i, size in enumerate(sizes) if size >= lo + 12]
        for row in rng.sample(choices, min(limit, len(choices))):
            k = rng.randint(lo, min(hi, sizes[row] - 12))
            offset = rng.randint(0, sizes[row] - 12 - k)
            edit = block(texts[row], offset, k)
            key = (name, row, "edge" if lo == hi else "between", lo, hi, k)
            yield key, edit


def save(path, data, check):
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    if check:
        assert path.read_bytes() == blob
    else:
        put(path, blob)


def make(check):
    # Source files contain no fitting inputs. They are already evaluation
    # material in the earlier policy study. These edits are correlated.
    import policy_benchmark as source

    snapshot = source.check_frozen()
    inputs = {}
    tags = []
    texts = []
    for name in SOURCES:
        files = source.paths(name)
        hashes = {p.name: digest(p) for p in files}
        assert hashes == snapshot["inputs"][name]
        inputs[name] = hashes
        rows = [s for path in files for s in json.loads(path.read_bytes())]
        for key, values in groups(name, rows):
            tags.append(key)
            texts.extend(values)
    counts = Counter(t[3] for t in tags if t[2] == "edge")
    assert set(counts) == set(LIMITS) and len(texts) == len(tags) * len(NAMES)
    save(KEYS, tags, check)
    save(INPUT, texts, check)
    result = {
        "sources": inputs,
        "generator": digest(ROOT / "lab/grid_inputs.py"),
        "policy": digest(source.FROZEN),
        "seed": SEED,
        "blocks": len(tags),
        "texts": len(texts),
        "bytes": sum(len(s.encode()) for s in texts),
        "unique": len(set(texts)),
        "documents": len({(t[0], t[1]) for t in tags}),
        "by_source": dict(Counter(t[0] for t in tags)),
        "crossing": {str(k): v for k, v in sorted(counts.items())},
        "between": sum(row[2] == "between" for row in tags),
        "inputs": digest(INPUT),
        "tags": digest(KEYS),
    }
    export(PANEL, result, check)
    print(
        result["blocks"],
        "edit groups",
        result["texts"],
        "texts",
        result["documents"],
        "source rows",
        result["bytes"],
        "bytes",
        flush=True,
    )


def verified():
    data = json.loads(PANEL.read_bytes())
    assert data["generator"] == digest(ROOT / "lab/grid_inputs.py")
    assert data["inputs"] == digest(INPUT)
    assert data["tags"] == digest(KEYS)
    return data


def labels(check, resume):
    import tiktoken
    import tokenizers

    data = verified()
    texts = json.loads(INPUT.read_bytes())
    assert len(texts) == data["texts"]
    routes = SOURCE / "methods.tsv"
    assert digest(routes) == pinned()["methods.tsv"]
    names = routes.read_text().splitlines()
    engines = {"tiktoken": tiktoken.__version__, "tokenizers": tokenizers.__version__}
    recorded = {
        "sources": digest(PANEL),
        "tools": engines,
        "methods": digest(routes),
        "families": {},
    }
    for i in EXACT:
        family = PROFILES[i][0]
        model, quality, route = names[i].split("\t")
        assert (model, quality) == PROFILES[i][1:] and quality == "exact"
        path = DIR / f"truth-{i}.bin"
        note = path.with_suffix(".json")
        key = {"sources": digest(PANEL), "tools": engines, "method": route}
        if resume and path.exists() and note.exists() and not check:
            old = json.loads(note.read_bytes())
            assert old["key"] == key and old["sha256"] == digest(path)
            result = old
        else:
            engine, count = reference(i, route)
            raw = pack(count(s) for s in texts)
            del count
            if check:
                assert raw == path.read_bytes()
            else:
                put(path, raw)
            result = {"engine": engine, "sha256": digest(path), "key": key}
            export(note, result, check)
        recorded["families"][family] = {
            "sha256": result["sha256"],
            "engine": result["engine"],
        }
        print(family, len(texts), result["engine"], flush=True)
    export(LABELS, recorded, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("make", "labels"))
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(parents=True, exist_ok=True)
    if args.action == "make":
        make(args.check)
    else:
        labels(args.check, args.resume)
