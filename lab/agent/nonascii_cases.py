"""Reserve high-non-ASCII search histories without inspecting tokenizer labels."""

import json
import re
from collections import Counter

import family_labels
import recheck_cases as base
import search_cases
import tail_inputs
import traces
import web_fit
from adapt_inputs import fingerprint, read
from build import digest
from residual_cases import pin
from traces import HERE, STEPS

PLAN = HERE / "NONASCII.md"
META = HERE / "nonascii_cases.json"
URL = base.URL.replace("0003.parquet", "0005.parquet")
SOURCE = base.BASE / "seeker-5.parquet"
SIZE = 510546676
SHA = "3d6b2e33f59c0da2cdfd5c127315bd1b8f14feb185b7272346ea8320ed660ab6"


def previous():
    full = set()
    seen = base.previous_questions(full)
    for row in traces.load(base.SOURCE, base.SIZE, base.SHA):
        seen.add(row["question"])
        pieces = list(search_cases.pieces(row["trajectory"]))
        if pieces:
            text = "".join(pieces)
            full.update(map(fingerprint, (text, search_cases.plain(text))))
    return seen, full


def identity():
    return {
        "plan": digest(PLAN),
        "previous": digest(base.META),
        "training": digest(web_fit.INPUTS),
        "url": URL,
        "sha": SHA,
    }


def fraction(s):
    b = s.encode()
    return len(re.sub(rb"[\x00-\x7f]+", b"", b)), len(b)


def ranked():
    web_fit.inputs()
    seen, full = previous()
    used = {fingerprint(s) for s, _ in family_labels.rows()}
    used.update(map(fingerprint, tail_inputs.training()))
    used.update(map(fingerprint, read(web_fit.WORK / "texts.json")))
    stats = Counter()
    eligible = []
    for j, row in enumerate(traces.load(SOURCE, SIZE, SHA)):
        key = row["question"]
        if key in seen:
            stats["excluded_key"] += 1
            continue
        parts = list(search_cases.pieces(row["trajectory"]))
        if len(parts) <= STEPS:
            stats["steps"] += 1
            continue
        first = "".join(parts[:-STEPS])
        if len(first.encode()) < 65536:
            stats["length"] += 1
            continue
        chunks = [first, *parts[-STEPS:]]
        high, n = fraction("".join(chunks))
        if 5 * high < 2 * n:
            stats["character_mix"] += 1
            continue
        renders = {"records": chunks, "plain": list(map(search_cases.plain, chunks))}
        keys = {fingerprint("".join(v)) for v in renders.values()}
        if (
            full & keys
            or used & keys
            or any(fingerprint(s) in used for v in renders.values() for s in v)
        ):
            stats["overlap"] += 1
            continue
        full.update(keys)
        seen.add(key)
        eligible.append(
            (
                fingerprint("Light-utf8/" + key),
                j,
                {
                    k: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()
                    for k, v in renders.items()
                },
            )
        )
    stats["eligible"] = len(eligible)
    print(stats, flush=True)
    return sorted(eligible), stats


def select():
    ranked_cases, stats = ranked()
    chosen = ranked_cases[:512]
    inputs = base.save("transfer", chosen)
    pin(META, dict(identity(), inventory=dict(stats), inputs=inputs))


def episodes(f):
    m = read(META)
    assert all(m[k] == v for k, v in identity().items())
    return base.load_episodes("transfer", f, m["inputs"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    select()
    for fmt in base.FORMATS:
        episodes(fmt)
