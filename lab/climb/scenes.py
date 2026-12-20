"""Prepare deterministic edit and streaming workloads from prior validation text only."""

import hashlib
import json
import os
import random
from pathlib import Path

WORK = Path(__file__).resolve().parents[2] / "target/climb/scenes"
PREV = Path(os.environ["REVIEW_CACHE"])
SEED = 290669


def read(name):
    return json.loads((PREV / name).read_bytes())


def prefix(s, n):
    return s.encode()[:n].decode(errors="ignore")


def revisions():
    changes = read("block_edits/changes.json")
    texts = read("edit_holdout/texts.json")
    meta = read("edit_holdout/kinds.json")
    blocks = []
    chars = []
    assert len(texts) == 4 * len(meta) == 4 * len(changes)
    for i, (left, removed, right, short, longer) in enumerate(changes):
        base = texts[4 * i]
        assert left + removed + right == base
        for at, update in zip(
            (len(base), 0, meta[i][3]), texts[4 * i + 1 : 4 * i + 4], strict=True
        ):
            new = update[at]
            assert base[:at] + new + base[at:] == update
            chars.append([base[:at], "", base[at:], [new]])
        blocks.append([left, removed, right, ["", short]])
        blocks.append([left, "", removed + right, [longer]])
    yield "characters", chars
    yield "blocks", blocks


def documents():
    rng = random.Random(SEED)
    raw = read("fresh/reserve_mix.json")
    meta = read("fresh/reserve_mix-meta.json")
    replies = [
        s
        for s, (k, _) in zip(raw, meta, strict=True)
        if k == "reply" and len(s.encode()) >= 512
    ]
    rng.shuffle(replies)
    snippets = [
        s for s in read("fresh/reserve_cmd.json") if 12 <= len(s.encode()) <= 96
    ]
    rng.shuffle(snippets)
    # Multiple bases and 16 successive revisions per document. Counter.recount
    # can reuse its previous revision, including unchanged newline-delimited blocks.
    for size in (512, 4096, 32768, 131072):
        items = []
        for j in range(6):
            words = replies[j::6]
            source = "\n\n".join(words)
            text = prefix((source + "\n\n") * (1 + size // len(source.encode())), size)
            left = prefix(text, size // 2)
            items.append([left, "", text[len(left) :], snippets[j * 16 : j * 16 + 16]])
        yield "template" + str(size), items
    # Same size and revisions but no convenient line breaks.
    items = []
    for j in range(6):
        source = " ".join(" ".join(replies[j::6]).split())
        text = prefix((source + " ") * (1 + 32768 // len(source.encode())), 32768)
        left = prefix(text, 16384)
        items.append([left, "", text[len(left) :], snippets[j * 16 : j * 16 + 16]])
    yield "continuous", items
    streams = []
    for reply in replies[:96]:
        s = prefix(reply, 2048)
        parts = []
        while s:
            t = prefix(s, 12)
            parts.append(t)
            s = s[len(t) :]
        streams.append(parts)
    yield "deltas", streams


def adversarial():
    templates = []
    for i in [0, 1, 2, 3, 7, 13, 31]:
        for u in [
            "3",
            "1234567890",
            "0.2",
            " ",
            "\n",
            "a",
            "abc",
            "token",
            "firstName",
            "こんにちは",
            "한국어",
            "👨‍👩‍👧‍👦",
            "⏩",
            "ß",
            "Á",
            "\\n",
            "->",
            "_",
            "{}",
            "==",
            '","',
            "://",
            "A\u0301",
        ]:
            for a, b in [("", ""), ("Left end:", "\nPlease continue")]:
                left = a + (u * (129 + i))
                right = (u * (93 + 2 * i)) + b
                templates.append((left, u, right, ["", "!", "42", "A", u * 2, u * 64]))
    yield "stress", templates


def main():
    WORK.mkdir(exist_ok=True, parents=True)
    manifest = {}
    for k, v in [*revisions(), *documents(), *adversarial()]:
        data = json.dumps(v, ensure_ascii=False).encode()
        if k == "deltas":
            stats = {
                "documents": len(v),
                "chunks": sum(map(len, v)),
                "bytes": sum(len("".join(s).encode()) for s in v),
            }
        else:
            stats = {
                "groups": len(v),
                "revisions": sum(len(t[-1]) for t in v),
                "inserted_bytes": sum(len(s.encode()) for t in v for s in t[-1]),
                "base_bytes": sum(len("".join(t[:3]).encode()) for t in v),
            }
        manifest[k] = {"sha256": hashlib.sha256(data).hexdigest(), **stats}
        (WORK / f"{k}.json").write_bytes(data)
        print(k, stats)
    (WORK / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
